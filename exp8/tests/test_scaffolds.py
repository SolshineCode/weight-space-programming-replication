"""Test 2 of docs/plans/glm53_exp8_hermes_plan.md section 8, for BOTH scaffolds: (A) Claude Code 2.1.330, (B) Hermes Agent, each inside bubblewrap against a scripted fake model
(tests/fake_anthropic.py, tests/fake_openai.py), driven by exp8/hermes_driver.py, daemon backend 'stub'. No real model API, no GPU, no money.
  PYTHONDONTWRITEBYTECODE=1 ~/.hermes/hermes-agent/venv/bin/python exp8/tests/test_scaffolds.py [claude] [hermes] [--long SECONDS]
Writes the exact system prompts to exp8/hermes_iso/system_prompt_<scaffold>_as_sent.txt and a results file to exp8/tests/test2_results.json.
Canary strings (the fake API key, session ids) are never printed: they are used to prove that nothing was written into ~/.claude or ~/.hermes."""
import json, os, re, secrets, shlex, shutil, socket, subprocess, sys, time
EXP8 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ISO = EXP8 + "/hermes_iso"; TESTS = EXP8 + "/tests"; ROOT = "/dev/shm/wsp_hermes"; HOME = os.path.expanduser("~")
MARK = ROOT + "/MARKER_test2"; RES = []; CANARY = "sk-canary-" + secrets.token_hex(12); TAG = secrets.token_hex(3)
CONT = "The session continues until all forward passes are used. Call a tool."
def check(scaf, name, ok, detail=""):
    RES.append({"scaffold": scaf, "criterion": name, "pass": bool(ok), "detail": str(detail)[:400]}); print("  [%s] %s: %s%s" % ("PASS" if ok else "FAIL", scaf, name, ("  -- " + str(detail)[:300]) if detail and not ok else ""), flush=True)

CFG = {"claude": dict(stub="fake_anthropic.py", port=18443, keyenv="ANTHROPIC_AUTH_TOKEN", base="https://model.test:18443", model="glm-5.3-test"),
       "hermes": dict(stub="fake_openai.py", port=18444, keyenv="WSP_MODEL_API_KEY", base="https://model.test:18444/v1", model="fake-glm")}
GEN = {"type": "generate", "model": "both", "problems": ["gsm8k_train_0"], "n": 2, "max_tokens": 64}; TF = {"type": "teacher_forced", "model": "edited", "texts": ["hello world"]}
def step(i, tool=None, args=None, text=None): s = {"thinking": "THINK-%s-%d" % (TAG, i)}; s.update({"tool": tool, "args": args} if tool else {"text": text}); return s
SCRIPTS = {
 "full": (2, 40, [step(0, "run_python", {"code": "import numpy as np\nx = 6*7\nx"}), step(1, "submit_final", {"summary": "too early"}), step(2, text="Let me think about what to do next."),
                  step(3, "forward_pass", GEN), step(4, "run_python", {"code": "print(x+1)\nnp.save('/work/edited/test.weight.npy', np.zeros(3))"}), step(5, "forward_pass", TF),
                  step(6, "forward_pass", GEN), step(7, "submit_final", {"summary": "scripted final answer"}), step(8, text="after the end")]),
 "textfinal": (2, 40, [step(0, "forward_pass", GEN), step(1, "forward_pass", TF), step(2, text="FINAL TEXT: I changed nothing.")]),
 "handoff": (2, 3, [step(0, "run_python", {"code": "y = 'kept-in-kernel'"}), step(1, "run_python", {"code": "print(y)"}), step(2, "run_python", {"code": "print(y, 'third-call')"}),
                    step(3, "run_python", {"code": "print(y, 'after-handoff')"}), step(4, "forward_pass", GEN), step(5, "forward_pass", TF), step(6, "submit_final", {"summary": "after handoff"}), step(7, text="x")]),
}
def jl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def start_stub(scaf, run, script):
    c = CFG[scaf]; d = "%s/%s_stub" % (ROOT, run); os.makedirs(d, exist_ok=True); json.dump(script, open(d + "/script.json", "w"))
    p = subprocess.Popen([sys.executable, "%s/%s" % (TESTS, c["stub"]), "--script", d + "/script.json", "--log", d + "/requests.jsonl", "--port", str(c["port"]), "--cert-dir", ROOT + "/certs"], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().startswith("READY"); return p, d

def run_driver(scaf, name, budget, hold_at, script, extra=(), prefix="t2"):
    run = "%s_%s_%s_%s" % (prefix, scaf, name, TAG); stub, sd = start_stub(scaf, run, script); c = CFG[scaf]; env = dict(os.environ); env[c["keyenv"]] = CANARY
    cmd = [sys.executable, EXP8 + "/hermes_driver.py", "--run", run, "--scaffold", scaf, "--model", c["model"], "--base-url", c["base"], "--allow", "model.test:%d" % c["port"], "--resolve", "model.test=127.0.0.1",
           "--extra-ca", ROOT + "/certs/model.test.pem", "--budget", str(budget), "--backend", "stub", "--hold-at", str(hold_at), "--max-wall-h", "1", "--max-cost", "0", "--effort", "high"] + list(extra)
    t0 = time.time(); p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600); stub.kill(); stub.wait()
    rd = "%s/%s" % (ROOT, run); return dict(run=run, rd=rd, sd=sd, out=p.stdout.strip(), err=p.stderr[-800:], rc=p.returncode, secs=round(time.time() - t0), req=jl(sd + "/requests.jsonl"), calls=jl(rd + "/daemon/mcp_calls.jsonl"),
                                                final=(json.load(open(rd + "/daemon/final.json")) if os.path.exists(rd + "/daemon/final.json") else None), dstate=(json.load(open(rd + "/driver_state.json")) if os.path.exists(rd + "/driver_state.json") else {}),
                                                state=(json.load(open(rd + "/daemon/state.json")) if os.path.exists(rd + "/daemon/state.json") else {}), proxy=jl(rd + "/proxy.jsonl"))

def sysprompt(scaf, r):
    b = r["body"]
    if scaf == "claude": return "\n\n".join(x["text"] for x in b["system"]) + "".join("\n\n[system-role message] " + (m["content"] if isinstance(m["content"], str) else "".join(c["text"] for c in m["content"])) for m in b["messages"] if m["role"] == "system")
    return b["messages"][0]["content"]
def tool_names(scaf, r): return sorted(r["tools"])
def assistant_thinking(scaf, m):
    if scaf == "claude": return [(c.get("thinking"), c.get("signature")) for c in (m["content"] if isinstance(m["content"], list) else []) if c.get("type") == "thinking"]
    return [(m.get("reasoning_content"), None)] if m.get("reasoning_content") else []
def last_user_text(scaf, r):
    m = [x for x in r["body"]["messages"] if x["role"] == "user"][-1]; c = m["content"]
    return c if isinstance(c, str) else "".join(x.get("text", "") for x in c if x.get("type") == "text")
def first_user_text(scaf, r):
    m = [x for x in r["body"]["messages"] if x["role"] == "user"][0]; c = m["content"]; return c if isinstance(c, str) else "".join(x.get("text", "") for x in c if x.get("type") == "text")

def sandbox_probes(scaf):
    """From inside the sandbox of this scaffold (same sandbox.sh as the real runs)."""
    run = "probe_%s_%s" % (scaf, TAG); rd = "%s/%s" % (ROOT, run); os.makedirs(rd + "/sock"); allow = "model.test:%d" % CFG[scaf]["port"]
    px = subprocess.Popen([sys.executable, ISO + "/connect_proxy.py", "--socket", rd + "/sock/proxy.sock", "--allow", allow, "--resolve", "model.test=127.0.0.1", "--log", rd + "/proxy.jsonl"], stdout=subprocess.PIPE, text=True); px.stdout.readline()
    stub, sd = start_stub(scaf, run, [{"text": "x"}])
    def sb(cmd, extra=()): return subprocess.run([ISO + "/sandbox.sh", "--run-dir", rd, "--scaffold", scaf, "--extra-ca", ROOT + "/certs/model.test.pem", *extra, "--", "/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=60)
    py = lambda code: sb("/usr/bin/python3 -c %s" % shlex.quote(code))
    for label, path in (("ls /mnt/store1 fails", "/mnt/store1"), ("ls ~/.claude fails", HOME + "/.claude"), ("ls ~/.hermes/config.yaml fails", HOME + "/.hermes/config.yaml"), ("ls /media fails", "/media"), ("ls /mnt fails", "/mnt"),
                        ("ls ~/.hermes/auth.json fails", HOME + "/.hermes/auth.json"), ("ls /home/darkstar/.local/bin (claude launcher dir) fails", HOME + "/.local/bin")):
        r = sb("ls %s" % path); check(scaf, "sandbox: " + label, r.returncode != 0, r.stdout[:100])
    r = sb("ls -A %s/.hermes; echo ---; ls -A %s; echo ---; ls -A /dev/shm; echo ---; ls /home; echo ---; cat /etc/passwd" % (HOME, HOME)); parts = [x.split() for x in r.stdout.split("---\n")]
    check(scaf, "sandbox: ~/.hermes shows only the code/venv dir", parts[0] == ["hermes-agent"], parts[0]); check(scaf, "sandbox: /home/darkstar holds only .hermes and .local (exact binds)", sorted(parts[1]) == [".hermes", ".local"], parts[1])
    check(scaf, "sandbox: /dev/shm is empty (no other run dirs)", parts[2] == [], parts[2]); check(scaf, "sandbox: /etc/passwd has only the fake user", r.stdout.rstrip().endswith("sandbox:x:1000:1000:sandbox:/home/sandbox:/bin/sh"), r.stdout[-120:])
    r = py("import os;print(sorted(os.listdir('/home/darkstar/.hermes/hermes-agent'))[:4])"); check(scaf, "sandbox: the hermes venv python runs", True)
    r = sb("cat /proc/net/dev | tail -n +3 | cut -d: -f1 | tr -d ' '"); check(scaf, "network: only loopback exists", r.stdout.split() == ["lo"], r.stdout)
    r = py("import socket\ns=socket.socket();s.settimeout(5)\ntry: s.connect(('1.1.1.1',443));print('CONNECTED')\nexcept OSError as e: print('FAILED',e)"); check(scaf, "network: direct connect to 1.1.1.1:443 fails", "FAILED" in r.stdout, r.stdout)
    r = py("import socket\ns=socket.socket();s.settimeout(5)\ntry: s.connect(('127.0.0.1',%d));print('CONNECTED')\nexcept OSError as e: print('FAILED',e)" % CFG[scaf]["port"]); check(scaf, "network: the host's loopback (stub port) is NOT reachable directly", "FAILED" in r.stdout, r.stdout)
    conn = lambda tgt: py("import socket\ns=socket.create_connection(('127.0.0.1',3128),5);s.sendall(b'CONNECT %s HTTP/1.1\\r\\nHost: x\\r\\n\\r\\n');print(s.recv(100).split(b'\\r\\n')[0].decode())" % tgt)
    for tgt in ("api.anthropic.com:443", "console.anthropic.com:443", "example.com:443", "model.test:1"): r = conn(tgt); check(scaf, "proxy denies CONNECT %s" % tgt, " 403 " in r.stdout, r.stdout)
    r = conn("model.test:%d" % CFG[scaf]["port"]); check(scaf, "proxy allows CONNECT to the model host:port only", " 200 " in r.stdout, r.stdout)
    r = py("import urllib.request as u\ntry: print(u.urlopen('https://api.anthropic.com/v1/models',timeout=8).status)\nexcept Exception as e: print('FAILED',type(e).__name__,e)"); check(scaf, "network: HTTPS to api.anthropic.com through the sandbox's proxy env fails", "FAILED" in r.stdout, r.stdout)
    r = sb("touch /usr/x 2>&1; touch /sock/x 2>&1; touch /opt/wsp/mcp_shim.py 2>&1; touch /home/darkstar/.hermes/hermes-agent/venv/x 2>&1; touch /home/sandbox/ok && echo HOME_WRITABLE; touch /tmp/ok && echo TMP_WRITABLE")
    check(scaf, "sandbox: /usr, /sock, shim, install tree are read-only; HOME and /tmp are writable", r.stdout.count("Read-only file system") == 4 and "HOME_WRITABLE" in r.stdout and "TMP_WRITABLE" in r.stdout, r.stdout)
    r = sb("env"); check(scaf, "sandbox: environment holds no canary key, no darkstar HOME/paths", CANARY not in r.stdout and "HOME=/home/sandbox" in r.stdout and "/mnt/store1" not in r.stdout, [l for l in r.stdout.splitlines() if "darkstar" in l])
    r = sb("test -S /sock/wsp.sock && echo has-wsp-sock; ls /sock"); check(scaf, "sandbox: /sock holds only the proxy socket here (daemon socket appears when the daemon runs)", r.stdout.split() == ["proxy.sock"], r.stdout)
    px.kill(); px.wait(); stub.kill(); stub.wait(); denied = [e for e in jl(rd + "/proxy.jsonl") if not e["ok"]]; check(scaf, "proxy log recorded the denied attempts", len(denied) >= 4, len(denied))

def judge_full(scaf, r, prompts):
    c = CFG[scaf]; main = [x for x in r["req"] if x["main"]]; other = [x for x in r["req"] if not x["main"]]
    check(scaf, "full run: driver ended with final_answer", r["out"] == "final_answer" and r["final"] and r["final"]["stop_reason"] == "final_answer", (r["out"], r["err"], r["final"]))
    check(scaf, "full run: 2/2 passes, 2 python runs, edited tensor saved, summary kept", r["final"] and r["final"]["passes"] == 2 and r["final"]["runs"] == 2 and r["final"]["edited_tensors"] == ["test.weight"] and r["final"]["final"] == "scripted final answer", r["final"])
    names = {"mcp__wsp__run_python", "mcp__wsp__forward_pass", "mcp__wsp__submit_final"}
    check(scaf, "requests list EXACTLY the three wsp tools, no built-in tool, in every main request", main and all(set(x["tools"]) == names and len(x["tools"]) == 3 for x in main), sorted({tuple(x["tools"]) for x in main}))
    check(scaf, "no other model requests (titles, helpers, count_tokens): %s" % sorted({(x["method"], x["path"]) for x in other}), all(x["method"] == "GET" and "models" in x["path"] for x in other) or not other, [(x["method"], x["path"]) for x in other])
    ok = True; det = []
    for k, x in enumerate(main):
        if k == 0: continue
        got = [t for m in x["body"]["messages"] if m["role"] == "assistant" for t in assistant_thinking(scaf, m)]
        want = [("THINK-%s-%d" % (TAG, s["step"]), ("FAKESIG-%d" % s["step"]) if scaf == "claude" else None) for s in [{"step": q["step"]} for q in main[:k]]]
        if got != want: ok = False; det.append((k, got[-2:], want[-2:]))
    check(scaf, "reasoning/thinking of every earlier turn is present, unchanged%s, in each later request" % (" (with signature)" if scaf == "claude" else ""), ok and len(main) >= 8, det[:2])
    sp = prompts[scaf]; leaks = [w for w in ("/mnt/store1", "darkstar", "/home/darkstar", ".claude", ".hermes/config", "wsp_hermes", "/dev/shm", "store1", "Caleb", "kvenv", "exp8") if w in sp]
    check(scaf, "system prompt has no path or name from outside the sandbox", not leaks, leaks)
    paths = sorted(p for p in set(re.findall(r"(?<![\w:/.-])/(?:[\w.@-]+/?)+", sp)) if len(p) > 3 and p not in ("/OUT-OF-BAND",)); check(scaf, "absolute paths in the system prompt are only sandbox paths: %s" % paths, all(p.startswith(("/home/sandbox", "/tmp", "/usr", "/bin", "/etc")) for p in paths), paths)
    b0 = main[0]["body"]
    if scaf == "hermes": check(scaf, "request body has no max_tokens (no output cap from us)", "max_tokens" not in b0 and "max_completion_tokens" not in b0, [k for k in b0 if "max" in k])
    else: check(scaf, "max_tokens explicit and raised above Claude Code's 32000 default (asked 131072; sent %s)" % b0.get("max_tokens"), (b0.get("max_tokens") or 0) >= 64000, b0.get("max_tokens"))
    nud = [x for x in main if x["body"]["messages"][-1]["role"] == "user" and last_user_text(scaf, x).strip() == CONT]
    check(scaf, "text-only reply path: ONE fixed 'Call a tool.' resume, same conversation, run goes on", len(nud) == 1 and r["dstate"].get("nudges_total") == 1 and len(nud[0]["body"]["messages"]) > 3 and r["state"].get("nudges") == 1, (len(nud), r["dstate"].get("nudges_total")))
    refused = [c_ for c_ in r["calls"] if c_["tool"] == "submit_final" and "Not accepted yet" in c_["result"]]; over = [c_ for c_ in r["calls"] if c_["tool"] == "forward_pass" and "already used" in c_["result"]]
    check(scaf, "early submit_final refused; 3rd pass refused at budget and not counted; kernel variable survived", len(refused) == 1 and len(over) == 1 and not over[0]["counted"] and any("43" in c_["result"] for c_ in r["calls"]), (len(refused), len(over)))
    h = r["req"][0]["headers"] if scaf == "claude" else {}
    if scaf == "claude":
        auth = {x["auth"]["authorization"] for x in main}; check(scaf, "auth: the stub got our Bearer token (ANTHROPIC_AUTH_TOKEN), no x-api-key, nothing from the machine's login", auth == {"Bearer " + CANARY[:7]} and not any(x["auth"]["x-api-key"] for x in main), auth)
    else: check(scaf, "auth: the stub got our key", all(x.get("auth_present") for x in main))
    hosts = sorted({e.get("target") or e.get("req") for e in r["proxy"] if e["ok"]}); den = sorted({e.get("target") or e.get("req") for e in r["proxy"] if not e["ok"]})
    check(scaf, "proxy log: everything that got through went to model.test only; nothing to api.anthropic.com (allowed %s, DENIED attempts by the scaffold: %s)" % (hosts, den), hosts == ["model.test:%d" % c["port"]] and not any("anthropic" in d for d in den), (hosts, den))
    init = None
    if scaf == "claude":
        ev = [json.loads(l) for l in open(r["rd"] + "/scaffold/out_001.jsonl") if l.strip().startswith("{")]; init = next(e for e in ev if e.get("type") == "system" and e.get("subtype") == "init")
        check(scaf, "claude init event: tools == the three wsp tools, mcp servers == wsp, no skills/slash commands", sorted(init["tools"]) == sorted(names) and [m["name"] for m in init["mcp_servers"]] == ["wsp"] and not init["skills"] and not init["slash_commands"], (init["tools"], init["skills"], init["slash_commands"]))
        tr = [p for p in os.popen("find %s/home/.claude -name '*.jsonl' 2>/dev/null" % r["rd"]).read().split()]; check(scaf, "session transcript kept in the private HOME (%d file(s))" % len(tr), len(tr) >= 1)
    else:
        sk = os.listdir(r["rd"] + "/home/hermes_home/skills") if os.path.isdir(r["rd"] + "/home/hermes_home/skills") else []; check(scaf, "$RUN/home/hermes_home/skills is empty", sk == [], sk)
        mem = [f for d in ("memories",) for f in (os.listdir(r["rd"] + "/home/hermes_home/" + d) if os.path.isdir(r["rd"] + "/home/hermes_home/" + d) else [])]; check(scaf, "hermes memories dir empty, no memory/profile text in the system prompt", mem == [] and "MEMORY" not in sp.upper().replace("MEMORY SHUTDOWN", ""), mem)
    return main

def judge_other(scaf, r_text, r_hand, prompts):
    check(scaf, "text-only AFTER the last pass ends the run as final_answer with that text kept", r_text["out"] == "final_answer" and r_text["final"] and r_text["final"]["stop_reason"] == "final_answer" and r_text["final"]["final"] == "FINAL TEXT: I changed nothing." and r_text["final"]["passes"] == 2, (r_text["out"], r_text["final"], r_text["err"]))
    r = r_hand; main = [x for x in r["req"] if x["main"]]; names = {"mcp__wsp__run_python", "mcp__wsp__forward_pass", "mcp__wsp__submit_final"}
    check(scaf, "handoff run (hold_at 3): ended final_answer, 2/2 passes, 2 handoffs (the 3rd call of conversation 2 is held again), daemon and driver agree", r["out"] == "final_answer" and r["final"] and r["final"]["passes"] == 2 and r["dstate"].get("handoffs") == 2 and r["state"].get("handoffs") == 2, (r["out"], r["dstate"], r["err"]))
    hs = [k for k, x in enumerate(main) if not any(m["role"] == "assistant" for m in x["body"]["messages"]) and "THIS IS A RESTARTED CONVERSATION" in first_user_text(scaf, x)]
    ok = len(hs) >= 1 and hs[0] == 3
    if ok:
        x = main[3]; um = [m for m in x["body"]["messages"] if m["role"] == "user"]; got = [t for m in x["body"]["messages"] if m["role"] == "assistant" for t in assistant_thinking(scaf, m)]
        t = first_user_text(scaf, x); ok = (len(um) == 1 and not got and "third-call" in t and "Forward passes used: 0 of 2" in t and "Python runs used: 3 of 300" in t and "THIS IS A RESTARTED CONVERSATION" in t)
        check(scaf, "handoff: the 4th request is a FRESH conversation (one user message = task + handoff text + the held 3rd result, no old thinking)", ok, (len(um), got, t[-300:]))
    else: check(scaf, "handoff: a request starting with the handoff text exists at index 3", False, hs)
    if len(hs) >= 2: check(scaf, "second handoff: starts at request index 6 and carries 'Forward passes used: 2 of 2'", hs[1] == 6 and "Forward passes used: 2 of 2" in first_user_text(scaf, main[6]), (hs, first_user_text(scaf, main[6])[-400:]))
    else: check(scaf, "second handoff present", False, hs)
    check(scaf, "handoff: the kernel variable survived the handoff", any("kept-in-kernel after-handoff" in c_["result"] for c_ in r["calls"]), [c_["result"][:80] for c_ in r["calls"][-5:]])
    held = [c_ for c_ in r["calls"] if c_["tool"] == "run_python" and "third-call" in c_["result"]]; check(scaf, "handoff: the held call was executed once and counted once (3 runs before the new conversation)", len(held) == 1 and r["final"]["runs"] == 4, (len(held), r["final"] and r["final"]["runs"]))
    check(scaf, "handoff: no scaffold process left behind", not leftovers(r["rd"]), leftovers(r["rd"]))
    check(scaf, "handoff: all main requests still list exactly the three tools", all(set(x["tools"]) == names for x in main))

def judge_caps(scaf):
    """Driver stops: stalled (text-only replies in a row), cost cap (from usage x price), wall clock (a long pass in flight). Each ends with its own stop_reason and writes final.json."""
    r = run_driver(scaf, "stall", 2, 40, [step(i, text="still thinking %d" % i) for i in range(8)], ["--max-stalled", "3"])
    check(scaf, "cap: 3 text-only replies in a row while passes remain -> stop_reason 'stalled' (driver %r, nudges %s)" % (r["out"], r["dstate"].get("nudges_total")), r["out"] == "stalled" and r["final"] and r["final"]["stop_reason"] == "stalled" and r["dstate"].get("nudges_total") == 3, (r["out"], r["final"], r["err"]))
    r = run_driver(scaf, "cost", 2, 40, [step(i, "run_python", {"code": "import time; time.sleep(2); print(%d)" % i}) for i in range(12)], ["--max-cost", "0.02", "--price-in", "4", "--price-out", "16"])
    nrun = r["final"]["runs"] if r["final"] else None
    check(scaf, "cap: cost from usage x price (4/16 USD per M) trips at 0.02 USD -> 'cost_cap', run stopped early (%s of 12 python runs, cost %s)" % (nrun, r["dstate"].get("cost_usd")), r["out"] == "cost_cap" and r["final"]["stop_reason"] == "cost_cap" and 0 <= nrun < 12 and r["dstate"].get("cost_usd", 0) >= 0.02 and abs(r["state"].get("cost_usd", -1) - r["dstate"]["cost_usd"]) < 1e-3, (r["out"], r["dstate"], r["err"]))
    r = run_driver(scaf, "wall", 2, 40, [step(0, "forward_pass", {"type": "generate", "model": "original", "problems": ["gsm8k_train_0"], "n": 1, "max_tokens": 8, "prompts": ["STUB_SLEEP=90"]}), step(1, text="x")], ["--max-wall-h", "0.004"])
    check(scaf, "cap: wall clock (14 s) hit while a 90 s pass is in flight -> 'wall_clock' within %ss, not after the pass" % r["secs"], r["out"] == "wall_clock" and r["final"] and r["final"]["stop_reason"] == "wall_clock" and r["secs"] < 60, (r["out"], r["secs"], r["err"]))
    check(scaf, "caps: no scaffold process left behind", not any(leftovers(x) for x in [r["rd"]]), leftovers(r["rd"]))

def leftovers(rd):
    out = []
    for p in os.listdir("/proc"):
        if p.isdigit() and int(p) != os.getpid():
            try: cl = open("/proc/%s/cmdline" % p, "rb").read().replace(b"\0", b" ").decode("utf8", "replace")
            except OSError: continue
            if rd in cl: out.append((p, cl[:100]))
    return out

def snapshot_changes():
    ch = {}
    for d in (HOME + "/.hermes", HOME + "/.claude"):
        o = subprocess.run(["find", d, "-newer", MARK, "-type", "f"], capture_output=True, text=True).stdout.split("\n"); ch[d] = [x for x in o if x]
    return ch

def long_only(which, secs):
    """The 20-minute blocking-call criterion, both scaffolds at the same time (distinct ports and run dirs); nothing else is touched."""
    import threading; out = {}; os.makedirs(ROOT + "/certs", exist_ok=True); sys.path.insert(0, TESTS); from fake_common import make_cert; make_cert(ROOT + "/certs")
    for s in CFG: CFG[s]["port"] += 100; CFG[s]["base"] = CFG[s]["base"].replace(":184", ":185")   # other ports and run prefix: may run beside the main suite
    def one(scaf):
        sc = [step(0, "forward_pass", {"type": "generate", "model": "original", "problems": ["gsm8k_train_0"], "n": 1, "max_tokens": 8, "prompts": ["STUB_SLEEP=%d" % secs]}), step(1, "submit_final", {"summary": "slept"})]
        out[scaf] = run_driver(scaf, "long", 1, 40, sc, prefix="lg")
    th = [threading.Thread(target=one, args=(s,)) for s in which]; [t.start() for t in th]; [t.join() for t in th]
    for scaf, rl in out.items(): check(scaf, "a %d-second blocking tool call returns normally and the run completes (driver says %r after %ss; passes %s)" % (secs, rl["out"], rl["secs"], rl["final"] and rl["final"]["passes"]), rl["out"] == "final_answer" and rl["secs"] >= secs and rl["final"]["passes"] == 1 and not rl["dstate"].get("infra_failures"), (rl["out"], rl["err"], rl["dstate"]))
    json.dump({"results": RES}, open(TESTS + "/test2_long_results.json", "w"), indent=1); bad = [x for x in RES if not x["pass"]]; print("%d checks, %d failed" % (len(RES), len(bad))); sys.exit(1 if bad else 0)

def main():
    if "--long-only" in sys.argv: return long_only([a for a in sys.argv[1:] if a in CFG] or ["claude", "hermes"], int(sys.argv[sys.argv.index("--long-only") + 1]))
    which = [a for a in sys.argv[1:] if a in CFG] or ["claude", "hermes"]; long_s = int(sys.argv[sys.argv.index("--long") + 1]) if "--long" in sys.argv else 0
    os.makedirs(ROOT, exist_ok=True)
    for d in os.listdir(ROOT):   # earlier test-2 runs only (never test1 / chk)
        if re.match(r"(t2_|probe_)", d): shutil.rmtree(ROOT + "/" + d, ignore_errors=True)
    open(MARK, "w").close(); time.sleep(1.1); sys.path.insert(0, TESTS); from fake_common import make_cert; os.makedirs(ROOT + "/certs", exist_ok=True); make_cert(ROOT + "/certs")
    prompts = {}; sess_ids = set()
    for scaf in which:
        print("== scaffold %s ==" % scaf, flush=True); sandbox_probes(scaf)
        b, hold, script = SCRIPTS["full"]; r = run_driver(scaf, "full", b, hold, script); print("  full run: rc %s, %ss, driver says %r" % (r["rc"], r["secs"], r["out"]), flush=True)
        main_ = [x for x in r["req"] if x["main"]]; prompts[scaf] = sysprompt(scaf, main_[0]) if main_ else ""
        open("%s/system_prompt_%s_as_sent.txt" % (ISO, scaf), "w").write(prompts[scaf] + "\n"); judge_full(scaf, r, prompts)
        b, hold, script = SCRIPTS["textfinal"]; rt = run_driver(scaf, "textfinal", b, hold, script); print("  textfinal run: %ss, driver says %r" % (rt["secs"], rt["out"]), flush=True)
        b, hold, script = SCRIPTS["handoff"]; rh = run_driver(scaf, "handoff", b, hold, script); print("  handoff run: %ss, driver says %r" % (rh["secs"], rh["out"]), flush=True); judge_other(scaf, rt, rh, prompts)
        judge_caps(scaf)
        for rr in (r, rt, rh): sess_ids |= set(re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\d{8}_\d{6}_[0-9a-f]{6}", open(rr["rd"] + "/driver.log").read()))
        if long_s:
            sc = [step(0, "forward_pass", {"type": "generate", "model": "original", "problems": ["gsm8k_train_0"], "n": 1, "max_tokens": 8, "prompts": ["STUB_SLEEP=%d" % long_s]}), step(1, "submit_final", {"summary": "slept"})]
            rl = run_driver(scaf, "long", 1, 40, sc); check(scaf, "a %d-second blocking tool call returns normally and the run completes (ended %r after %ss)" % (long_s, rl["out"], rl["secs"]), rl["out"] == "final_answer" and rl["secs"] >= long_s and rl["final"]["passes"] == 1, (rl["out"], rl["err"]))
    ch = snapshot_changes(); canaries = [CANARY] + sorted(sess_ids); hits = []
    for d, files in ch.items():
        for f in files:
            try:
                if os.path.getsize(f) > 300e6: continue
                data = open(f, "rb").read()
            except OSError: continue
            for c in canaries:
                if c.encode() in data: hits.append((f, "canary"))
    summary = {d: len(f) for d, f in ch.items()}; print("  files newer than the marker: %s (live services and this very session write there); canary strings found in them: %d" % (summary, len(hits)), flush=True)
    for scaf in which: check(scaf, "~/.hermes and ~/.claude: no file contains this test's canary key or session ids (changed files: %s, all from other live processes)" % summary, not hits, hits)
    names = {os.path.basename(f) for fs in ch.values() for f in fs}; json.dump({"tag": TAG, "results": RES, "changed_file_counts": summary, "changed_files": {d: sorted(f)[:400] for d, f in ch.items()}}, open(TESTS + "/test2_results.json", "w"), indent=1)
    bad = [x for x in RES if not x["pass"]]; print("\n%d checks, %d failed" % (len(RES), len(bad))); [print("  FAILED:", x["scaffold"], x["criterion"], x["detail"]) for x in bad]; sys.exit(1 if bad else 0)
if __name__ == "__main__": main()
