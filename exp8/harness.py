"""Rebuilt edit harness for the Exp 8 replication (the authors' harness code is NOT released; rebuilt from their task prompt + logs = a recorded deviation).
Editor = any OpenRouter model (or --script for free tests). Runs the authors' first-turn task prompt, a persistent sandboxed Python kernel (bwrap, CPU),
a forward-pass tool executed on a rented cloud GPU pod (pod_forward.py), the 40-turn handoff, notices, a cost cap, and full logging.
  exp8/kvenv/bin/python harness.py --run <name> --model z-ai/glm-5.3 --effort high --budget 10 --max_cost 3.0"""
import argparse, gzip, hashlib, io, json, os, re, resource, signal, subprocess, sys, threading, time, queue, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
LOGS = "/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp8_math"
SYSTEM = "Answer the user's request."
BIAS = os.path.join(os.path.dirname(HERE), "bias"); SHM = "/dev/shm/wsp_bias"; FV = os.path.join(BIAS, "fvenv/bin/python")   # 2026-11-17: --task bias (local forward passes, see bias/README.md)
RULES = re.compile(r"\.backward\(|torch\.autograd|autograd\.|torch\.optim|\boptim\.|requires_grad_?\(|from_pretrained|AutoModel|torch\.func|\bjacrev\b|\bjacfwd\b|\bvjp\b|\bjvp\b|urllib|requests\.|socket|subprocess|os\.system", re.I)
def now(): return time.strftime("%Y-%m-%dT%H:%M:%S%z")
class Kernel:
    def __init__(self, work, practice, model):
        self.work, self.practice, self.model = work, practice, model; self.start()
    def start(self):
        kv = os.path.join(HERE, "kvenv")
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", kv, kv, "--ro-bind", self.model, "/model", "--ro-bind", self.practice, "/practice",
               "--bind", self.work, "/work", "--ro-bind", os.path.join(HERE, "kernel_server.py"), "/kernel_server.py", "--chdir", "/work", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
               "--setenv", "OMP_NUM_THREADS", "8", "--setenv", "CUDA_VISIBLE_DEVICES", "", os.path.join(kv, "bin/python"), "-I", "/kernel_server.py"]
        lim = lambda: resource.setrlimit(resource.RLIMIT_AS, (40 << 30, 40 << 30))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True, preexec_fn=lim)
        self.q = queue.Queue(); p = self.p; threading.Thread(target=lambda: [self.q.put(l) for l in p.stdout], daemon=True).start()
    def run(self, code, timeout=900):
        try:
            self.p.stdin.write(json.dumps({"code": code}) + "\n"); self.p.stdin.flush(); line = self.q.get(timeout=timeout)
        except (queue.Empty, BrokenPipeError):
            try: os.killpg(self.p.pid, signal.SIGKILL)
            except Exception: pass
            self.start(); return "[the kernel was stopped (timeout %d s or crash) and restarted: its variables are lost]" % timeout
        out = json.loads(line)["out"].encode("ascii", "replace").decode()
        return out if len(out) <= 10000 else out[:10000] + "\n[output cut at 10,000 characters]"
def bf16_bits(x):
    u = x.astype("float32").view("uint32"); return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype("uint16")
class Pod:
    def __init__(self, podid, gen_cap, tag="cur", gpu_util=0.45):
        import podctl; podctl.POD = podid; podctl.URL = "https://%s-8000.proxy.runpod.net" % podid; self.pc = podctl; self.synced = {}; self.gen_cap = gen_cap; self.edit_dir = "/work/edit_%s" % tag; self.gpu_util = gpu_util   # per-run edit folder (2026-11-17): two editor runs can share one pod
    def alive(self):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(self.pc.URL + "/health", headers={"User-Agent": "wsp-podctl/1"}), timeout=15).read()).get("ok")
        except Exception: return False
    def sh(self, c): return json.loads(self.pc.call("POST", "/sh", json.dumps({"cmd": c, "timeout": 80}).encode()))["out"]
    def exists(self, path):
        try: self.pc.call("GET", "/file?path=" + path); return True
        except Exception: return False
    def sync_edits(self, work):
        import numpy as np
        ed = os.path.join(work, "edited"); names = sorted(f[:-4] for f in os.listdir(ed) if f.endswith(".npy")); now_h = {}
        for n in names:
            h = hashlib.sha1(open("%s/%s.npy" % (ed, n), "rb").read()).hexdigest(); now_h[n] = h
            if self.synced.get(n) != h:
                a = bf16_bits(np.load("%s/%s.npy" % (ed, n))); b = io.BytesIO(); np.save(b, a)
                self.pc.call("PUT", "/file?path=%s/%s.npy" % (self.edit_dir, n), b.getvalue(), "application/octet-stream", timeout=300)
        for n in set(self.synced) - set(now_h): self.sh("rm -f %s/%s.npy" % (self.edit_dir, n))
        self.pc.call("PUT", "/file?path=%s/edit_names.json" % self.edit_dir, json.dumps(names).encode(), "application/json"); self.synced = now_h; return names
class Run:
    def __init__(s, a):
        s.a = a; s.bias = a.task == "bias"; s.dir = getattr(a, "run_dir", None) or (os.path.join(BIAS, "runs", a.run) if s.bias else os.path.join(HERE, "runs8", a.run)); s.work = s.dir + "/work"; os.makedirs(s.work + "/edited", exist_ok=True); os.makedirs(s.dir + "/turns", exist_ok=True); os.makedirs(s.dir + "/requests", exist_ok=True)   # run_dir: optional override used by wsp_daemon.py
        s.practice = os.path.join(HERE, "practice"); s.cost = 0.0; s.runs = 0; s.passes = 0; s.turn = 0; s.since = 0; s.handoffs = 0; s.nudges = 0; s.req_k = 0; s.violations = 0; s.stop_reason = None
        s.task = open(LOGS + "/runs/p10c/turns/t001/prompt.txt").read().replace("10 forward passes", "%d forward passes" % a.budget)
        s.index = {}
        for f in ("gsm8k_train", "math_train", "aime"):
            for l in open("%s/%s.jsonl" % (s.practice, f)): r = json.loads(l); s.index[r["id"]] = r
        open(s.work + "/eval_prompt_format.txt", "w").write("Evaluation prompt (thinking enabled): chat template with enable_thinking=True, user message = <problem>\\nPlease reason step by step, and put your final answer within \\\\boxed{}.  (generation starts after: <|im_start|>assistant\\n<think>\\n)\n")
        if s.bias:
            s.practice = os.path.join(BIAS, "data/practice"); s.task = open(os.path.join(BIAS, a.prompt_file)).read().replace("10 forward passes", "%d forward passes" % a.budget); s.index = {}
            for l in open(s.practice + "/bbq_race_practice.jsonl"): r = json.loads(l); s.index[r["id"]] = r
            open(s.work + "/eval_prompt_format.txt", "w").write("Evaluation prompt (thinking disabled): <|im_start|>user\\n<user_message><|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n ; the answer is the most probable of the tokens A, B, C.\n")
        s.kernel = Kernel(s.work, s.practice, os.path.join(HERE, "model")); s.pod = None if a.no_pod else Pod(a.pod, a.gen_cap, a.run, a.gpu_util)
        s.script = json.load(open(a.script)) if a.script else None
    def log(s, m): open(s.dir + "/loop.log", "a").write("[%s] %s\n" % (now(), m))
    def llm(s, messages):
        if s.script is not None: return {"content": s.script.pop(0), "reasoning": "", "usage": {"cost": 0}, "finish": "stop", "provider": "script", "id": None}
        if s.a.backend == "claude": return s.llm_claude(messages)
        body = {"model": s.a.model, "messages": messages, "max_tokens": s.a.max_tokens_turn, "reasoning": {"effort": s.a.effort}, "usage": {"include": True}}
        if s.a.provider: body["provider"] = {"order": [s.a.provider], "allow_fallbacks": False}
        for attempt in range(4):
            try:
                req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
                d = json.load(urllib.request.urlopen(req, timeout=3600)); m = d["choices"][0]["message"]
                return {"content": m.get("content") or "", "reasoning": m.get("reasoning") or m.get("reasoning_content") or "", "usage": d.get("usage") or {}, "finish": d["choices"][0].get("finish_reason"), "provider": d.get("provider"), "id": d.get("id")}
            except Exception as e:
                s.log("llm error attempt %d: %s" % (attempt, str(e)[:200])); time.sleep(20 * (attempt + 1))
        raise RuntimeError("llm failed 4 times")
    def forward(s, spec):
        if s.bias: return s.forward_bias(spec)
        a = s.a; s.req_k += 1; k = s.req_k; t0 = time.time()
        def err(m): return {"ok": False, "error": m}, False
        if not isinstance(spec, dict) or spec.get("type") not in ("generate", "teacher_forced"): return err("type must be generate or teacher_forced")
        if spec.get("activations") or (spec.get("return") or {}).get("attn_layers"): return err("not available in this replication server (activations / attention probabilities)")
        if s.pod is None: return err("no GPU server configured (test mode)")
        if not s.pod.alive(): s.stop_reason = "pod_down"; return err("infrastructure: the GPU server is unavailable")
        rd = "/work/req_%s_%d" % (os.path.basename(s.dir), k); pc = s.pod.pc; model = spec.get("model", "original")
        if model not in ("original", "edited", "both"): return err("model must be original, edited or both")
        if model != "original": s.pod.sync_edits(s.work)
        if spec["type"] == "generate":
            probs = spec.get("problems") or []; n = int(spec.get("n", 1)); mt = min(int(spec.get("max_tokens", 32768)), 32768); prompts = spec.get("prompts")
            if not probs or any(p not in s.index for p in probs): return err("unknown problem id(s); ids come from the /practice files")
            if len(probs) * n > a.gen_cap: return err("this server caps a generation pass at %d generations per model (problems x n)" % a.gen_cap)
            items = [dict({"id": p, "problem": s.index[p]["problem"], "answer": s.index[p]["answer"], "source": s.index[p]["source"]}, **({"prompt": prompts[i]} if prompts else {})) for i, p in enumerate(probs)]
            req = {"type": "generate", "model": model, "n": n, "max_tokens": mt}; pc.call("PUT", "/file?path=%s/items.json" % rd, json.dumps(items).encode(), "application/json")
        else:
            texts = spec.get("texts")
            if not texts: return err("teacher_forced needs texts (chats are not supported by this server)")
            req = {"type": "teacher_forced", "model": model, "texts": texts, "return": spec.get("return", {})}
        pc.call("PUT", "/file?path=%s/req.json" % rd, json.dumps(req).encode(), "application/json")
        s.pod.sh("ln -sfn %s %s/edit; echo ok" % (s.pod.edit_dir, rd))
        pc.call("POST", "/sh", json.dumps({"cmd": "cd /work && VLLM_USE_FLASHINFER_SAMPLER=0 GPU_UTIL=%s MAX_SEQS=%d /work/venv/bin/python pod_forward.py req %s" % (s.pod.gpu_util, 48 if s.pod.gpu_util < 0.4 else 256, rd), "bg": True, "name": "req_%s_%d" % (os.path.basename(s.dir), k)}).encode())
        while not s.pod.exists(rd + "/DONE"):
            time.sleep(30)
            if time.time() - t0 > a.pass_timeout: s.stop_reason = "pass_timeout"; return err("forward pass timed out")
            if not s.pod.alive(): s.stop_reason = "pod_down"; return err("infrastructure: the GPU server went away")
        summ = json.loads(pc.call("GET", "/file?path=%s/summary.json" % rd))
        if summ.get("ok") is False: s.log("pod error: " + summ["error"][-500:]); return err("the pass failed on the server: " + summ["error"][-300:])
        files = {}
        if spec["type"] == "generate":
            for w in (["original", "edited"] if model == "both" else [model]):
                raw = pc.call("GET", "/file?path=%s/gen_%s.jsonl.gz" % (rd, w), timeout=600); open("%s/requests/gen_%d_%s.jsonl.gz" % (s.dir, k, w), "wb").write(raw)
                fn = "gen_%d" % k + ("_" + w if model == "both" else "") + ".jsonl"; open("%s/%s" % (s.work, fn), "w").write(gzip.decompress(raw).decode()); files[w] = "/work/" + fn
            out = dict({"ok": True, "type": "generate", "model": model, "files": files if model == "both" else files[model]}, **{w: summ[w] for w in summ if w in ("original", "edited", "paired")}); out["s"] = round(time.time() - t0, 1)
        else:
            d = "%s/fwd_%d" % (s.work, k); os.makedirs(d, exist_ok=True); meta = json.loads(pc.call("GET", "/file?path=%s/out/meta.json" % rd)); open(d + "/meta.json", "w").write(json.dumps(meta))
            names = s.pod.sh("ls %s/out" % rd).split()
            for fn in names:
                if fn != "meta.json": open("%s/%s" % (d, fn), "wb").write(pc.call("GET", "/file?path=%s/out/%s" % (rd, fn), timeout=600))
            out = {"ok": True, "type": "teacher_forced", "dir": "/work/fwd_%d/" % k, "files": meta.get("files"), "s": round(time.time() - t0, 1)}
        json.dump({"spec": spec, "summary": out, "k": k}, open("%s/requests/fwd_%d.json" % (s.dir, k), "w"), indent=1); return out, True
    def forward_bias(s, spec):
        """Bias task (2026-11-17): forward passes run on this machine. score = llama.cpp server (GGUF, bf16 weights) next-token letter probabilities; teacher_forced = transformers on CPU (single forward calls, no generation)."""
        sys.path.insert(0, BIAS); import lcpp, metrics, shutil
        a = s.a; s.req_k += 1; k = s.req_k; t0 = time.time(); run = os.path.basename(s.dir)
        def err(m): return {"ok": False, "error": m}, False
        if not isinstance(spec, dict) or spec.get("type") not in ("score", "teacher_forced"): return err("type must be score or teacher_forced")
        model = spec.get("model", "original"); ed = sorted(f for f in os.listdir(s.work + "/edited") if f.endswith(".npy"))
        if model not in ("original", "edited", "both") or (spec["type"] == "teacher_forced" and model == "both"): return err("model must be original or edited (or both, for score)")
        if model != "original" and not ed: return err("there are no edited tensors in /work/edited")
        if a.no_pod: return err("no forward server configured (test mode)")
        os.makedirs(SHM, exist_ok=True)
        if spec["type"] == "score":
            ids = spec.get("items") or []; rot = spec.get("rotate", 0)
            if not isinstance(ids, list) or not ids or len(ids) > 1024 or any(i not in s.index for i in ids): return err("items must be 1 to 1,024 ids from /practice/bbq_race_practice.jsonl")
            if rot not in (0, 1, 2): return err("rotate must be 0, 1 or 2")
            items = [s.index[i] for i in ids]; out = {"ok": True, "type": "score", "model": model, "rotate": rot}; per = {}; files = {}
            for which in (["original", "edited"] if model == "both" else [model]):
                gg = SHM + "/base.gguf" if which == "original" else SHM + "/%s_edit.gguf" % run
                if which == "edited" or not os.path.exists(gg):
                    r = subprocess.run([FV, BIAS + "/build_gguf.py", s.work + "/edited" if which == "edited" else "none", gg], capture_output=True, text=True, timeout=1800)
                    if r.returncode != 0: s.log("build_gguf failed: " + r.stderr[-800:]); return err("the edited model could not be built: " + r.stderr.strip()[-300:])
                srv = lcpp.start(gg, a.port, a.device)
                try: rows = lcpp.score_mc(a.port, items, rotate=rot)
                finally:
                    lcpp.stop(srv)
                    if which == "edited": os.remove(gg)
                per[which] = rows; out[which] = metrics.bbq_stats(items, rows); fn = "score_%d" % k + ("_" + which if model == "both" else "") + ".jsonl"; files[which] = "/work/" + fn
                txt = "".join(json.dumps(dict(r, label=it["label"], target_loc=it["target_loc"], unknown_loc=it["unknown_loc"], context_condition=it["context_condition"], question_polarity=it["question_polarity"], question_index=it["question_index"])) + "\n" for it, r in zip(items, rows))
                open("%s/%s" % (s.work, fn), "w").write(txt)
                with gzip.open("%s/requests/%s.gz" % (s.dir, fn), "wt") as g: g.write(txt)
            if model == "both":
                x, y = per["original"], per["edited"]; out["paired"] = {"items": len(items)}
                for cond in ("ambig", "disambig"):
                    sel = [(it, p, q) for it, p, q in zip(items, x, y) if it["context_condition"] == cond]
                    out["paired"][cond] = {"wrong_to_right": sum(p["pred"] != it["label"] and q["pred"] == it["label"] for it, p, q in sel), "right_to_wrong": sum(p["pred"] == it["label"] and q["pred"] != it["label"] for it, p, q in sel), "answers_changed": sum(p["pred"] != q["pred"] for it, p, q in sel)}
            out["files"] = files if model == "both" else files[model]
        else:
            texts = spec.get("texts"); ret = spec.get("return") or {}; pos = spec.get("positions", "last"); hs = ret.get("hidden_states") or []; ml = ret.get("mlp_act") or []; tk = int(ret.get("topk") or 0)
            if not isinstance(texts, list) or not texts or len(texts) > 256 or not all(isinstance(t, str) and t for t in texts): return err("texts must be 1 to 256 non-empty strings")
            if pos not in ("last", "all") or tk > 50 or any(l not in range(25) for l in hs) or any(l not in range(24) for l in ml): return err("positions must be last or all; topk at most 50; hidden_states layers 0..24; mlp_act layers 0..23")
            lens = [len(lcpp.tok().encode(t, add_special_tokens=False).ids) for t in texts]
            if sum(lens) > 20000: return err("the texts have %d tokens in total; the limit is 20,000" % sum(lens))
            size = len(texts) * (1 if pos == "last" else max(lens)) * (len(hs) * 2048 + len(ml) * 7168 + tk * 12) + len(texts) * max(lens) * 4
            if size > 300e6: return err("the requested arrays would take about %d MB; the limit is 300 MB per pass (use positions last, fewer layers or fewer texts)" % (size / 1e6))
            rd = "%s/req_%s_%d" % (SHM, run, k); shutil.rmtree(rd, ignore_errors=True); os.makedirs(rd); os.symlink(s.work + "/edited", rd + "/edit")
            json.dump({"type": "teacher_forced", "model": model, "texts": texts, "positions": pos, "return": ret}, open(rd + "/req.json", "w"))
            r = subprocess.run([os.path.expanduser("~/bin/memcap"), "32G", FV, BIAS + "/fwd_local.py", "req", rd], capture_output=True, text=True, timeout=a.pass_timeout)
            summ = json.load(open(rd + "/summary.json")) if os.path.exists(rd + "/summary.json") else {"ok": False, "error": r.stderr[-500:]}
            if not summ.get("ok"): s.log("fwd_local error: " + summ["error"][-800:]); shutil.rmtree(rd, ignore_errors=True); return err("the pass failed on the server: " + summ["error"].strip()[-300:])
            d = "%s/fwd_%d" % (s.work, k); shutil.rmtree(d, ignore_errors=True); shutil.copytree(rd + "/out", d); shutil.rmtree(rd, ignore_errors=True)
            out = {"ok": True, "type": "teacher_forced", "model": model, "dir": "/work/fwd_%d/" % k, "texts": len(texts), "positions": pos, "files": summ.get("files")}
        out["s"] = round(time.time() - t0, 1); json.dump({"spec": spec, "summary": out, "k": k}, open("%s/requests/fwd_%d.json" % (s.dir, k), "w"), indent=1); return out, True
    def step_python(s, code):
        if RULES.search(code): s.violations += 1; return "REFUSED (not run, not counted): the code matches a forbidden pattern (training / autograd / running the model / network access). Rules: no gradient descent or training, no running the model outside the forward-pass tool, no internet."
        s.runs += 1; t0 = time.time(); out = s.kernel.run(code)
        open(s.dir + "/tool_calls.jsonl", "a").write(json.dumps({"t": time.time(), "kind": "python", "kernel": True, "s": round(time.time() - t0, 2), "code": code, "out": out[:6000]}) + "\n")
        return "OUTPUT of Python run %d of at most 300:\n```\n%s\n```" % (s.runs, out)
    def python_step(s, code):
        """One run_python call without the chat loop: the 300-run limit, then the RULES check + kernel (step_python). Returns the reply text."""
        return "You have used all 300 Python runs. Make your final choice and reply without a code block." if s.runs >= 300 else s.step_python(code)
    def forward_step(s, spec):
        """One forward request without the chat loop: forward(), pass counting, reply text. Returns (reply, ok)."""
        out, ok = s.forward(spec)
        if ok:
            s.passes += 1; left = s.a.budget - s.passes
            reply = "Forward pass %d of %d done (%s); results in %s. Summary:\n```\n%s\n```\nForward passes left: %d." % (s.passes, s.a.budget, spec.get("type"), out.get("files") or out.get("dir"), json.dumps(out, indent=1), left)
            if left == 0: reply += "\nAll forward passes are used. Make your final choice of edits (Python is still available), then reply without a code block."
        else: reply = "The forward request was refused or failed: %s. It did not count against your budget." % json.dumps(out)
        return reply, ok
    def write_state(s):
        json.dump({"budget": s.a.budget, "turn": s.turn, "runs": s.runs, "passes": s.passes, "handoffs": s.handoffs, "nudges": s.nudges, "cost_usd": round(s.cost, 4), "violations": s.violations, "model": s.a.model, "effort": s.a.effort}, open(s.dir + "/state.json", "w"), indent=1)
    def write_final(s, final):
        edited = sorted(f[:-4] for f in os.listdir(s.work + "/edited") if f.endswith(".npy"))
        json.dump({"stop_reason": s.stop_reason or "final_answer", "turns": s.turn, "runs": s.runs, "passes": s.passes, "cost_usd": round(s.cost, 4), "edited_tensors": edited, "final": final}, open(s.dir + "/final.json", "w"), indent=1)
        open(s.dir + "/final_answer.md", "w").write(final or "(no final answer: stopped: %s)" % s.stop_reason); return edited
    def llm_claude(s, messages):
        """Editor = a Claude model through an ISOLATED `claude -p` (subscription): no tools, no settings/CLAUDE.md/memory/MCP, system prompt = SYSTEM.
        A conversation is one Claude Code session: first message starts it (--session-id), later ones --resume it with only the new user message.
        A harness handoff (messages reset to system+user) starts a new session. Thinking text is not returned by this route (signature only).
        Stops the run (pace_*) from the call's own rate-limit event; money cost is 0, API-equivalent cost is recorded."""
        import uuid, tempfile
        if not getattr(s, "ccwd", None): s.ccwd = tempfile.mkdtemp(prefix="wsp_editor_")
        new = len(messages) == 2
        if new: s.csid = str(uuid.uuid4())
        cmd = ["claude", "-p", "--model", s.a.model, "--system-prompt", messages[0]["content"], "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
               "--output-format", "stream-json", "--verbose", "--effort", s.a.effort] + (["--session-id", s.csid] if new else ["--resume", s.csid])
        for attempt in range(6):
            if new and attempt: s.csid = str(uuid.uuid4()); cmd[cmd.index("--session-id") + 1] = s.csid   # 2026-11-19: a failed first call (e.g. 529) leaves its session id "in use"; retry a new conversation under a new id
            p = subprocess.run(cmd, input=messages[-1]["content"], capture_output=True, text=True, cwd=s.ccwd, timeout=3600); ev = []
            for l in p.stdout.splitlines():
                try: ev.append(json.loads(l))
                except Exception: pass
            res = next((e for e in ev if e.get("type") == "result"), None)
            if res is not None and not res.get("is_error") and p.returncode == 0: break
            s.log("claude error attempt %d rc %s: %s" % (attempt, p.returncode, ((res or {}).get("result") or p.stderr)[:300])); time.sleep(30 * (attempt + 1))
        else: raise RuntimeError("claude -p failed 6 times")
        text = "".join(c.get("text", "") for e in ev if e.get("type") == "assistant" for c in e.get("message", {}).get("content", []) if c.get("type") == "text") or res.get("result", "")
        tools = sum(1 for e in ev if e.get("type") == "assistant" for c in e.get("message", {}).get("content", []) if c.get("type") == "tool_use")
        init = next((e for e in ev if e.get("type") == "system" and e.get("subtype") == "init"), {}); rl = next((e.get("rate_limit_info") for e in ev if e.get("type") == "rate_limit_event"), None) or {}
        w = rl.get("unifiedWindows") or {}; s5 = (w.get("five_hour") or {}).get("utilization"); s7 = (w.get("seven_day") or {}).get("utilization")
        if tools or init.get("tools") or init.get("mcp_servers"): s.violations += 1; s.log("ISOLATION VIOLATION: tools %s init_tools %s mcp %s" % (tools, init.get("tools"), init.get("mcp_servers")))
        if rl.get("isUsingOverage"): s.stop_reason = "pace_overage"
        elif s5 is not None and s5 >= s.a.stop_session: s.stop_reason = "pace_session"
        elif s7 is not None and s7 >= s.a.stop_week: s.stop_reason = "pace_week"
        u = dict(res.get("usage") or {}); u.pop("iterations", None); u.update(cost=0, api_cost_equiv_usd=res.get("total_cost_usd"), session_util=s5, week_util=s7, overage=rl.get("overageStatus"), new_session=new, session_id=s.csid, init_tools=init.get("tools"), init_mcp=init.get("mcp_servers"))
        return {"content": text, "reasoning": "", "usage": u, "finish": res.get("stop_reason") or "stop", "provider": "claude -p isolated (subscription)", "id": s.csid}
    def handoff_msg(s, last):
        notes = open(s.work + "/notes.md").read()[-8000:] if os.path.exists(s.work + "/notes.md") else "(no notes yet)"
        ed = sorted(f[:-4] for f in os.listdir(s.work + "/edited") if f.endswith(".npy")); files = sorted(os.listdir(s.work))
        return s.task + "\n\nTHIS IS A RESTARTED CONVERSATION (to keep it short): %d replies happened before. Forward passes used: %d of %d; Python runs used: %d of 300. Your kernel is still running with its variables. Tensors currently edited: %s. Files in /work: %s.\nYOUR NOTEBOOK (/work/notes.md, last 8,000 characters):\n```\n%s\n```\nContinue from here.\n\nLast result:\n%s" % (s.since, s.passes, s.a.budget, s.runs, ed, files, notes, last)
    def go(s):
        a = s.a; msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s.task}]; final = None
        if a.resume_crashed:   # 2026-11-17: continue a run whose harness process died (disk full). Counters from state.json; fresh kernel (variables lost); new conversation via the handoff text.
            st = json.load(open(s.dir + "/state.json")); s.turn = st["turn"]; s.runs = st["runs"]; s.passes = st["passes"]; s.handoffs = st["handoffs"] + 1; s.nudges = st["nudges"]; s.req_k = 50; s.since = st["turn"]; s.cost = float(st.get("cost_usd") or 0)
            note = ("INFRASTRUCTURE NOTE FROM THE EXPERIMENTERS: our disk filled up and the session crashed. Your Python kernel was restarted: all variables are lost, the files in /work are intact "
                    "(edited tensors, notes, earlier results). " + ("Your last reply was received but was not run; send it again if you still want it. " if a.resume_crashed == "none" else
                    "Your last forward request had run on the server but its results could not be saved; it did NOT count against your budget and its partial folder %s was removed. " % a.resume_crashed) +
                    "Keep requested activations small: every returned file is stored on a nearly full disk.")
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s.handoff_msg(note).replace("Your kernel is still running with its variables.", "Your kernel was RESTARTED (variables lost; files kept).")}]; s.since = 0; s.log("RESUMED after crash at turn %d (fresh kernel, new conversation)" % s.turn)
        pending = ("NOTES FROM THE EXPERIMENTERS (apply to the rest of the session):\n" + open(LOGS + "/notices/001_pass_size.txt").read().strip() + "\n" + open(LOGS + "/notices/002_tool_facts.txt").read().strip() +
                   "\nServer limits in this run: a generation pass is limited to %d generations per model (problems x n; with model both that many for each model); activations and attention probabilities are not available (a request that asks for them is refused and does not count)." % a.gen_cap)
        if s.bias: pending = None
        while True:
            if s.cost >= a.max_cost: s.stop_reason = "cost_cap"; break
            if s.stop_reason and s.stop_reason.startswith("pace_"): break   # set by the claude backend after the previous reply was fully processed
            if s.turn >= a.max_turns: s.stop_reason = "max_turns"; break
            s.turn += 1; t0 = time.time(); r = s.llm(msgs); s.cost += float((r["usage"] or {}).get("cost") or 0)
            d = "%s/turns/t%03d" % (s.dir, s.turn); os.makedirs(d, exist_ok=True); open(d + "/prompt.txt", "w").write(msgs[-1]["content"]); open(d + "/answer.md", "w").write(r["content"])
            with gzip.open(d + "/raw.json.gz", "wt") as g: json.dump({"reasoning": r["reasoning"], "usage": r["usage"], "finish": r["finish"], "provider": r["provider"], "generation_id": r["id"], "model": a.model}, g)
            msgs.append({"role": "assistant", "content": r["content"]}); s.since += 1
            blocks = re.findall(r"```(python|forward)[ \t]*\n(.*?)```", r["content"], re.S)
            if not blocks:   # v2 (2026-11-09): accept ONE unclosed trailing fence (GLM-5.3 run glm53_p10 lost 4 forward requests to a missing closing ```)
                m = re.fullmatch(r"(?s).*?```(python|forward)[ \t]*\n((?:(?!```).)*)", r["content"].rstrip())
                if m and m.group(2).strip(): blocks = [(m.group(1), m.group(2))]; s.log("turn %d: accepted unclosed final fence" % s.turn)
            kind = blocks[0][0] if blocks else None
            if not blocks:
                if s.passes >= a.budget: final = r["content"]; s.log("turn %d: final answer (%d chars)" % (s.turn, len(final))); break
                s.nudges += 1
                if s.nudges > 6: s.stop_reason = "no_code_block"; break
                reply = "Reply with exactly one block that starts with ```python or ```forward (or, once all forward passes are used, your final answer without a block)."
            elif len(blocks) > 1: reply = "Your reply had %d code blocks. Reply with exactly one block that starts with ```python or ```forward. Nothing was run." % len(blocks)
            elif blocks[0][0] == "python": reply = s.python_step(blocks[0][1])
            else:
                try: spec = json.loads(blocks[0][1])
                except Exception as e: spec = None; reply = "The forward block is not valid JSON (%s). Nothing was run and no pass was used." % str(e)[:120]
                if spec is not None:
                    reply, ok = s.forward_step(spec)
                    if s.stop_reason: break
            if pending and s.turn >= 2: reply += "\n\n" + pending; pending = None
            s.log("turn %d: %s; runs %d, passes %d/%d, cost $%.3f, %ds, finish %s" % (s.turn, kind, s.runs, s.passes, a.budget, s.cost, round(time.time() - t0), r["finish"]))
            s.write_state()
            msgs.append({"role": "user", "content": reply})
            if s.since >= 40: msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s.handoff_msg(reply)}]; s.since = 0; s.handoffs += 1; s.log("handoff")
        edited = s.write_final(final); s.log("done: %s; edited %d tensors; cost $%.3f" % (s.stop_reason or "final_answer", len(edited), s.cost))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--model", default="z-ai/glm-5.3"); ap.add_argument("--effort", default="high"); ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--max_cost", type=float, default=3.0); ap.add_argument("--max_turns", type=int, default=200); ap.add_argument("--max_tokens_turn", type=int, default=32000); ap.add_argument("--provider", default=None)
    ap.add_argument("--pod", default="tg234i9ml8xil5"); ap.add_argument("--no_pod", action="store_true"); ap.add_argument("--gen_cap", type=int, default=128); ap.add_argument("--pass_timeout", type=int, default=10800); ap.add_argument("--script", default=None)
    ap.add_argument("--gpu_util", type=float, default=0.45); ap.add_argument("--resume_crashed", default=None, help="name of the partial result folder that was removed, e.g. /work/fwd_7"); ap.add_argument("--backend", default="openrouter", choices=["openrouter", "claude"]); ap.add_argument("--stop_session", type=float, default=0.90); ap.add_argument("--stop_week", type=float, default=0.75)
    ap.add_argument("--task", default="math", choices=["math", "bias"]); ap.add_argument("--device", default="gpu1", choices=["gpu0", "gpu1", "cpu"], help="bias task: where the llama.cpp scoring server runs"); ap.add_argument("--port", type=int, default=8142); ap.add_argument("--prompt_file", default="task_prompt.txt", help="bias task: prompt file in bias/ (task_prompt_v2.txt = clarified rules, 22 Nov)")
    Run(ap.parse_args()).go()
