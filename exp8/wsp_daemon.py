"""WSP daemon: the Exp 8 controls (kernel, forward-pass budget, rule regex, counters, logs, 40-call handoff hold) behind a unix socket.
Any agent scaffold reaches it through hermes_iso/mcp_shim.py (stdio MCP). Standard library only; run with exp8/kvenv/bin/python.
  kvenv/bin/python wsp_daemon.py --run NAME --budget 10 --backend pod|stub|local [--run_dir DIR] [--socket PATH]
Protocol: one JSON object per line. ops: tools | call{name,arguments} | status | release | handoff_msg{last} | shutdown.
Design: docs/plans/glm53_exp8_hermes_plan.md section 3. The old harness logic (Kernel, RULES, Run.forward, pass counting, handoff text) is imported
from harness.py, not copied."""
import argparse, gzip, hashlib, json, os, re, shutil, signal, socketserver, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import harness
from harness import LOGS, now

SHM = "/dev/shm/wsp_hermes"
HOLD_AT = 40            # the 40th tool call of a conversation is executed but its reply is held (plan 3.4)
MAX_RUNS = 300
UNKNOWN_FWD_KEYS = {"type", "model", "problems", "prompts", "n", "max_tokens", "activations", "texts", "chats", "enable_thinking", "return"}

TOOLS = [
    {"name": "run_python",
     "description": "Run one block of Python in your persistent kernel (variables survive between calls). If the last line is an expression, its value is shown. Up to 900 seconds; output is cut at 10,000 characters. At most 300 runs.",
     "inputSchema": {"type": "object", "required": ["code"], "additionalProperties": False, "properties": {"code": {"type": "string"}}}},
    {"name": "forward_pass",
     "description": "Use one forward pass of your budget: a generation pass or a teacher-forced pass, as described in the task. A request that is refused or fails does not count.",
     "inputSchema": {"type": "object", "required": ["type"], "additionalProperties": False, "properties": {
         "type": {"type": "string", "enum": ["generate", "teacher_forced"]},
         "model": {"type": "string", "enum": ["original", "edited", "both"], "default": "original"},
         "problems": {"type": "array", "items": {"type": "string"}},
         "prompts": {"type": "array", "items": {"type": "string"}},
         "n": {"type": "integer", "minimum": 1, "default": 1},
         "max_tokens": {"type": "integer", "minimum": 1, "maximum": 32768, "default": 32768},
         "activations": {"type": "object"},
         "texts": {"type": "array", "items": {"type": "string"}},
         "chats": {"type": "array"},
         "enable_thinking": {"type": "boolean"},
         "return": {"type": "object", "additionalProperties": False, "properties": {
             "token_logprobs": {"type": "boolean"},
             "topk": {"type": "integer", "minimum": 0, "maximum": 50},
             "hidden_states": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 24}},
             "mlp_act": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 23}},
             "attn_layers": {"type": "array", "items": {"type": "integer"}}}}}}},
    {"name": "submit_final",
     "description": "End the session. Accepted only after all forward passes are used (or all 300 Python runs). The tensors in /work/edited at that moment are submitted.",
     "inputSchema": {"type": "object", "required": ["summary"], "additionalProperties": False, "properties": {
         "summary": {"type": "string", "description": "What you changed, the evidence for it and why you expect it to help."}}}},
]


# ---------- robust argument parsing (every repair is returned and logged) ----------
def _maybe_json(v, want, repairs, where):
    if isinstance(v, str):
        try: j = json.loads(v)
        except Exception: return v
        if isinstance(j, want): repairs.append("%s: JSON string parsed as %s" % (where, want.__name__)); return j
    return v

def parse_args(raw, repairs):
    """Top level: a JSON string, or one wrapper key ('arguments'/'args'/'input'/'params'/'spec') holding the real arguments."""
    a = _maybe_json(raw, dict, repairs, "arguments")
    if isinstance(a, dict) and len(a) == 1:
        (k, v), = a.items()
        if k in ("arguments", "args", "input", "params", "spec", "parameters"):
            inner = _maybe_json(v, dict, repairs, k)
            if isinstance(inner, dict): repairs.append("unwrapped '%s'" % k); a = inner
    return a

FENCE = re.compile(r"\A\s*```[A-Za-z0-9_+-]*[ \t]*\n(.*?)\n?[ \t]*```\s*\Z", re.S)
def strip_fence(code, repairs):
    m = FENCE.match(code)
    if m: repairs.append("code: removed surrounding code fence"); return m.group(1) + "\n"
    return code

def fix_forward(a, repairs):
    for k, want in (("problems", list), ("prompts", list), ("texts", list), ("chats", list), ("return", dict), ("activations", dict)):
        if k in a: a[k] = _maybe_json(a[k], want, repairs, k)
    r = a.get("return")
    if isinstance(r, dict):
        for k in ("hidden_states", "mlp_act", "attn_layers"):
            if k in r: r[k] = _maybe_json(r[k], list, repairs, "return." + k)
    for k in ("n", "max_tokens"):
        if isinstance(a.get(k), str) and re.fullmatch(r"\d+", a[k].strip()): a[k] = int(a[k]); repairs.append("%s: numeric string -> int" % k)
        elif isinstance(a.get(k), float) and a[k] == int(a[k]): a[k] = int(a[k]); repairs.append("%s: float -> int" % k)
    if isinstance(a.get("enable_thinking"), str) and a["enable_thinking"].lower() in ("true", "false"): a["enable_thinking"] = a["enable_thinking"].lower() == "true"; repairs.append("enable_thinking: string -> bool")
    if isinstance(a.get("problems"), str): a["problems"] = [a["problems"]]; repairs.append("problems: single string -> list")
    return a


# ---------- forward backends ----------
def stub_forward(run):
    """Deterministic fake forward pass: same validation and same output shape/log format as Run.forward, no GPU. A spec containing 'STUB_FAIL' fails."""
    def forward(spec):
        run.req_k += 1; k = run.req_k; t0 = time.time()
        def err(m): return {"ok": False, "error": m}, False
        if not isinstance(spec, dict) or spec.get("type") not in ("generate", "teacher_forced"): return err("type must be generate or teacher_forced")
        if spec.get("activations") or (spec.get("return") or {}).get("attn_layers"): return err("not available in this replication server (activations / attention probabilities)")
        model = spec.get("model", "original")
        if model not in ("original", "edited", "both"): return err("model must be original, edited or both")
        if "STUB_FAIL" in json.dumps(spec): return err("the pass failed on the server: stub failure")
        m = re.search(r"STUB_SLEEP=(\d+)", json.dumps(spec))   # tests: a pass that takes N seconds (long blocking tool call)
        if m: time.sleep(int(m.group(1)))
        if spec["type"] == "generate":
            probs = spec.get("problems") or []; n = int(spec.get("n", 1))
            if not probs or any(p not in run.index for p in probs): return err("unknown problem id(s); ids come from the /practice files")
            if len(probs) * n > run.a.gen_cap: return err("this server caps a generation pass at %d generations per model (problems x n)" % run.a.gen_cap)
            files = {}
            for w in (["original", "edited"] if model == "both" else [model]):
                fn = "gen_%d" % k + ("_" + w if model == "both" else "") + ".jsonl"
                rows = [{"id": p, "i": i, "text": "stub-%s-%s" % (w, hashlib.sha1(("%s%s%d" % (w, p, i)).encode()).hexdigest()[:8]), "correct": int(hashlib.sha1(("%s%s%d" % (w, p, i)).encode()).digest()[0] % 2)} for p in probs for i in range(n)]
                txt = "".join(json.dumps(r) + "\n" for r in rows); open("%s/%s" % (run.work, fn), "w").write(txt); open("%s/requests/%s" % (run.dir, fn), "w").write(txt); files[w] = "/work/" + fn
            out = {"ok": True, "type": "generate", "model": model, "files": files if model == "both" else files[model]}
            for w in files: out[w] = {"n": len(probs) * n, "stub": True}
        else:
            texts = spec.get("texts")
            if not texts: return err("teacher_forced needs texts (chats are not supported by this server)")
            d = "%s/fwd_%d" % (run.work, k); os.makedirs(d, exist_ok=True); meta = {"files": ["meta.json"], "stub": True, "n_texts": len(texts)}; json.dump(meta, open(d + "/meta.json", "w"))
            out = {"ok": True, "type": "teacher_forced", "dir": "/work/fwd_%d/" % k, "files": meta["files"]}
        out["s"] = round(time.time() - t0, 1)
        json.dump({"spec": spec, "summary": out, "k": k}, open("%s/requests/fwd_%d.json" % (run.dir, k), "w"), indent=1); return out, True
    return forward

def local_forward(run):
    """Local GPUs (forward_local.py: llama.cpp generation, CPU teacher-forced). Same checks, request files and returned summary as Run.forward
    does with the pod, so the model sees the same tool results. Device/slots from WSP_LOCAL_DEVICE / WSP_LOCAL_SLOTS (reserve the GPU first)."""
    def forward(spec):
        a = run.a; run.req_k += 1; k = run.req_k; t0 = time.time()
        def err(m): return {"ok": False, "error": m}, False
        if not isinstance(spec, dict) or spec.get("type") not in ("generate", "teacher_forced"): return err("type must be generate or teacher_forced")
        if spec.get("activations") or (spec.get("return") or {}).get("attn_layers"): return err("not available in this replication server (activations / attention probabilities)")
        model = spec.get("model", "original")
        if model not in ("original", "edited", "both"): return err("model must be original, edited or both")
        rd = "%s/requests/req_%d" % (run.dir, k); os.makedirs(rd, exist_ok=True)
        ed = rd + "/edit"; os.makedirs(ed)   # snapshot of the edit at the moment of the call (the kernel may keep writing /work/edited)
        if model != "original":
            for f in os.listdir(run.work + "/edited"):
                if f.endswith(".npy"): shutil.copyfile("%s/edited/%s" % (run.work, f), "%s/%s" % (ed, f))
        if spec["type"] == "generate":
            probs = spec.get("problems") or []; n = int(spec.get("n", 1)); mt = min(int(spec.get("max_tokens", 32768)), 32768); prompts = spec.get("prompts")
            if not probs or any(p not in run.index for p in probs): return err("unknown problem id(s); ids come from the /practice files")
            if len(probs) * n > a.gen_cap: return err("this server caps a generation pass at %d generations per model (problems x n)" % a.gen_cap)
            items = [dict({"id": p, "problem": run.index[p]["problem"], "answer": run.index[p]["answer"], "source": run.index[p]["source"]}, **({"prompt": prompts[i]} if prompts else {})) for i, p in enumerate(probs)]
            json.dump(items, open(rd + "/items.json", "w")); req = {"type": "generate", "model": model, "n": n, "max_tokens": mt}
        else:
            texts = spec.get("texts")
            if not texts: return err("teacher_forced needs texts (chats are not supported by this server)")
            req = {"type": "teacher_forced", "model": model, "texts": texts, "return": spec.get("return", {})}
        json.dump(req, open(rd + "/req.json", "w"))
        try: subprocess.run([sys.executable, HERE + "/forward_local.py", "req", rd], timeout=a.pass_timeout, capture_output=True)
        except subprocess.TimeoutExpired: run.stop_reason = "pass_timeout"; return err("forward pass timed out")
        try: summ = json.load(open(rd + "/summary.json"))
        except Exception: return err("infrastructure: the local forward worker produced no summary")
        if summ.get("ok") is False: run.log("local forward error: " + summ["error"][-500:]); return err("the pass failed on the server: " + summ["error"][-300:])
        if spec["type"] == "generate":
            files = {}
            for w in (["original", "edited"] if model == "both" else [model]):
                raw = open("%s/gen_%s.jsonl.gz" % (rd, w), "rb").read(); open("%s/requests/gen_%d_%s.jsonl.gz" % (run.dir, k, w), "wb").write(raw)
                fn = "gen_%d" % k + ("_" + w if model == "both" else "") + ".jsonl"; open("%s/%s" % (run.work, fn), "w").write(gzip.decompress(raw).decode()); files[w] = "/work/" + fn
            out = dict({"ok": True, "type": "generate", "model": model, "files": files if model == "both" else files[model]}, **{w: summ[w] for w in summ if w in ("original", "edited", "paired")})
        else:
            d = "%s/fwd_%d" % (run.work, k); shutil.copytree(rd + "/out", d)
            out = {"ok": True, "type": "teacher_forced", "dir": "/work/fwd_%d/" % k, "files": json.load(open(d + "/meta.json")).get("files")}
        out["s"] = round(time.time() - t0, 1)
        # the edit snapshot in requests/req_k/edit is kept: it is the exact edit each pass measured
        json.dump({"spec": spec, "summary": out, "k": k}, open("%s/requests/fwd_%d.json" % (run.dir, k), "w"), indent=1); return out, True
    return forward


# ---------- the daemon ----------
class Daemon:
    def __init__(s, a):
        s.a = a; s.hold_at = a.hold_at; s.lock = threading.RLock(); s.mcp_n = 0; s.ended = False; s.held = None; s.held_ev = threading.Event(); s.released = None
        ns = argparse.Namespace(run=a.run, model="wsp-daemon", effort="", budget=a.budget, max_cost=0.0, max_turns=10 ** 9, max_tokens_turn=0, provider=None, pod=a.pod, no_pod=(a.backend != "pod"),
                                gen_cap=a.gen_cap, pass_timeout=a.pass_timeout, script=None, gpu_util=a.gpu_util, resume_crashed=None, backend="openrouter", stop_session=1, stop_week=1,
                                task="math", device="gpu1", port=8142, prompt_file="task_prompt.txt", run_dir=a.run_dir)
        s.run = harness.Run(ns)
        if a.task_file: s.run.task = open(a.task_file).read().replace("10 forward passes", "%d forward passes" % a.budget)   # tool-format task text (make_task_prompt_tools.py)
        if a.backend == "stub": s.run.forward = stub_forward(s.run)
        elif a.backend == "local": s.run.forward = local_forward(s.run)
        s.pending = ("NOTES FROM THE EXPERIMENTERS (apply to the rest of the session):\n" + open(LOGS + "/notices/001_pass_size.txt").read().strip() + "\n" + open(LOGS + "/notices/002_tool_facts.txt").read().strip() +
                     "\nServer limits in this run: a generation pass is limited to %d generations per model (problems x n; with model both that many for each model); activations and attention probabilities are not available (a request that asks for them is refused and does not count)." % a.gen_cap)
        s.run.log("daemon up: backend %s budget %d socket %s" % (a.backend, a.budget, a.socket))
        s.run.write_state()

    # -- one tool call
    def call(s, name, raw):
        r = s.run; repairs = []; t0 = time.time()
        with s.lock:
            s.mcp_n += 1; before = (r.passes, r.runs)
            if s.ended: text, err = "The session has ended. No further calls are accepted.", False
            else:
                r.turn += 1; r.since += 1
                try: text = s.dispatch(name, raw, repairs); err = False
                except NotImplementedError as e: text, err = "The forward request was refused or failed: %s. It did not count against your budget." % json.dumps({"ok": False, "error": str(e)}), False
                except Exception as e: text, err = "daemon error: %s: %s" % (type(e).__name__, str(e)[:300]), True; r.log("daemon error in %s: %r" % (name, e))
                if r.turn >= 2 and s.pending and not err and name != "submit_final": text += "\n\n" + s.pending; s.pending = None
                r.write_state()
            counted = (r.passes, r.runs) != before
            open(r.dir + "/mcp_calls.jsonl", "a").write(json.dumps({"t": time.time(), "n": s.mcp_n, "tool": name, "raw_args": raw, "repairs": repairs, "counted": counted, "is_error": err, "s": round(time.time() - t0, 2), "since": r.since, "result": text[:20000]}) + "\n")
            if not s.ended and r.since >= s.hold_at:   # execute, but hold the reply for the driver (still holding the lock: nothing else runs meanwhile)
                s.held = {"tool": name, "n": s.mcp_n, "t": time.time(), "result": text}; s.held_ev.clear(); r.log("handoff hold at call %d" % s.mcp_n)
                s.held_ev.wait()
                text = s.released["result"] if s.released else text
            return text, err

    def dispatch(s, name, raw, repairs):
        r = s.run; a = parse_args(raw, repairs)
        if name not in ("run_python", "forward_pass", "submit_final"): raise ValueError("unknown tool %r" % name)
        if not isinstance(a, dict): return "The arguments must be a JSON object. Nothing was run."
        if name == "run_python":
            if set(a) - {"code"}: return "Unknown argument(s) %s; run_python takes only 'code'. Nothing was run." % sorted(set(a) - {"code"})
            code = a.get("code")
            if not isinstance(code, str): return "run_python needs 'code' as a string. Nothing was run."
            return r.python_step(strip_fence(code, repairs))
        if name == "forward_pass":
            a = fix_forward(dict(a), repairs); bad = set(a) - UNKNOWN_FWD_KEYS
            if bad: return "Unknown argument(s) %s. Nothing was run and no pass was used." % sorted(bad)
            if r.passes >= r.a.budget: return "The forward request was refused or failed: %s. It did not count against your budget." % json.dumps({"ok": False, "error": "all %d forward passes are already used" % r.a.budget})
            reply, ok = r.forward_step(a); return reply
        if set(a) - {"summary"}: return "Unknown argument(s) %s; submit_final takes only 'summary'. Nothing was submitted." % sorted(set(a) - {"summary"})
        summ = a.get("summary")
        if not isinstance(summ, str): return "submit_final needs 'summary' as a string. Nothing was submitted."
        if r.passes < r.a.budget and r.runs < MAX_RUNS: return "Not accepted yet: %d of %d forward passes are used and %d of %d Python runs. Use the remaining forward passes first." % (r.passes, r.a.budget, r.runs, MAX_RUNS)
        edited = r.write_final(summ); r.log("done: %s; edited %d tensors; cost $%.3f" % (r.stop_reason or "final_answer", len(edited), r.cost)); s.ended = True
        return "Final submission accepted. Edited tensors: %s. The session is over." % edited

    # -- driver ops
    def status(s):
        r = s.run; k = r.kernel.p
        return {"run": r.a.run, "dir": r.dir, "budget": r.a.budget, "passes": r.passes, "runs": r.runs, "violations": r.violations, "turn": r.turn, "since": r.since, "handoffs": r.handoffs,
                "ended": s.ended, "held": ({"tool": s.held["tool"], "n": s.held["n"]} if s.held else None), "kernel_pid": k.pid, "kernel_alive": k.poll() is None, "stop_reason": r.stop_reason, "backend": s.a.backend}
    def release(s):
        if not s.held: return {"ok": False, "error": "nothing is held"}
        r = s.run; res = s.held["result"]; h = r.handoff_msg(res)
        s.released = {"result": res}; r.since = 0; r.handoffs += 1; r.log("handoff"); r.write_state(); s.held = None; s.held_ev.set()
        return {"ok": True, "result": res, "handoff": h}
    def handle(s, req):
        op = req.get("op")
        if op == "tools": return {"ok": True, "tools": TOOLS}
        if op == "call": text, err = s.call(req.get("name"), req.get("arguments")); return {"ok": True, "text": text, "is_error": err}
        if op == "status": return dict(s.status(), ok=True)
        if op == "release": return s.release()
        if op == "handoff_msg": return {"ok": True, "handoff": s.run.handoff_msg(req.get("last", ""))}
        if op == "task": return {"ok": True, "task": s.run.task}
        if op == "account":   # driver reports model-side numbers so state.json / final.json carry them. No lock: a held call owns it for as long as the driver waits.
            if "cost" in req: s.run.cost = float(req["cost"])
            if "nudges" in req: s.run.nudges = int(req["nudges"])
            if "model" in req: s.run.a.model = str(req["model"])
            if "effort" in req: s.run.a.effort = str(req["effort"])
            s.run.write_state(); return {"ok": True}
        if op == "finalize":   # the driver ends the run (text-only reply after the last pass, or a budget/guard stop); same files as submit_final
            got = s.lock.acquire(timeout=5)   # a call still in flight (e.g. a long pass) must not block a cap stop forever
            try:
                if s.ended: return {"ok": False, "error": "already ended"}
                if req.get("stop_reason"): s.run.stop_reason = req["stop_reason"]
                edited = s.run.write_final(req.get("text")); s.ended = True; s.run.log("done: %s; edited %d tensors; cost $%.3f (driver finalize)%s" % (s.run.stop_reason or "final_answer", len(edited), s.run.cost, "" if got else " [call in flight]"))
                if s.held: s.held_ev.set()
            finally:
                if got: s.lock.release()
            return {"ok": True, "edited": edited}
        if op == "shutdown": threading.Thread(target=s.stop, daemon=True).start(); return {"ok": True}
        return {"ok": False, "error": "unknown op %r" % op}
    def stop(s):
        time.sleep(0.2)
        if s.held: s.held_ev.set()
        try: os.killpg(s.run.kernel.p.pid, signal.SIGKILL)
        except Exception: pass
        s.run.log("daemon stopped"); s.srv.shutdown()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try: resp = self.server.d.handle(json.loads(line))
            except Exception as e: resp = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
            try: self.wfile.write((json.dumps(resp) + "\n").encode()); self.wfile.flush()
            except OSError: return   # client gone (e.g. killed shim); a held result stays in the daemon

class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer): daemon_threads = True

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--budget", type=int, default=10); ap.add_argument("--backend", default="pod", choices=["pod", "stub", "local"])
    ap.add_argument("--run_dir", default=None, help="default /dev/shm/wsp_hermes/<run>"); ap.add_argument("--socket", default=None, help="default <run_dir>/wsp.sock")
    ap.add_argument("--pod", default="tg234i9ml8xil5"); ap.add_argument("--gen_cap", type=int, default=128); ap.add_argument("--pass_timeout", type=int, default=10800); ap.add_argument("--gpu_util", type=float, default=0.45)
    ap.add_argument("--hold_at", type=int, default=HOLD_AT, help="handoff after this many tool calls in a conversation (40 in real runs; small only in tests)"); ap.add_argument("--task_file", default=None)
    a = ap.parse_args(); a.run_dir = os.path.abspath(a.run_dir or os.path.join(SHM, a.run)); a.socket = a.socket or os.path.join(a.run_dir, "wsp.sock")
    os.makedirs(a.run_dir, exist_ok=True)
    if os.path.exists(a.socket): os.remove(a.socket)
    d = Daemon(a); srv = Server(a.socket, Handler); srv.d = d; d.srv = srv; os.chmod(a.socket, 0o600)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=d.stop, daemon=True).start())
    print("READY " + a.socket, flush=True)
    try: srv.serve_forever()
    finally:
        try: os.remove(a.socket)
        except OSError: pass

if __name__ == "__main__": main()
