"""Test 1 of docs/plans/glm53_exp8_hermes_plan.md section 8: the daemon + MCP shim with the stub forward backend. No model, no Hermes, no GPU, no network.
Run:  PYTHONDONTWRITEBYTECODE=1 ~/.hermes/hermes-agent/venv/bin/python exp8/tests/test_daemon.py     (the Hermes venv is used read-only: it has mcp)
The client is a real MCP client (stdio) talking to hermes_iso/mcp_shim.py; the daemon runs under exp8/kvenv/bin/python."""
import asyncio, json, os, re, shutil, signal, subprocess, sys, time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
EXP8 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PLAN = os.path.join(os.path.dirname(EXP8), "docs/plans/glm53_exp8_hermes_plan.md")
KV = os.path.join(EXP8, "kvenv/bin/python"); SHIM = os.path.join(EXP8, "hermes_iso/mcp_shim.py"); ROOT = "/dev/shm/wsp_hermes/test1"; ME = sys.executable
RES = []
def check(name, ok, detail=""):
    RES.append((name, bool(ok))); print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + detail) if detail and not ok else ""), flush=True)

def start_daemon(run, budget, backend):
    rd = "%s/%s" % (ROOT, run); shutil.rmtree(rd, ignore_errors=True)
    p = subprocess.Popen([KV, os.path.join(EXP8, "wsp_daemon.py"), "--run", run, "--budget", str(budget), "--backend", backend, "--run_dir", rd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = p.stdout.readline()
    if not line.startswith("READY"): raise RuntimeError("daemon did not start: %s %s" % (line, p.stderr.read()))
    return p, rd, rd + "/wsp.sock"
def rpc(sock, req):
    import socket
    with socket.socket(socket.AF_UNIX) as c:
        c.connect(sock); c.sendall((json.dumps(req) + "\n").encode()); b = b""
        while not b.endswith(b"\n"): b += c.recv(1 << 20)
    return json.loads(b)
def jl(path): return [json.loads(l) for l in open(path)]
def session(sock): return stdio_client(StdioServerParameters(command=ME, args=[SHIM], env={"WSP_SOCKET": sock, "PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"}))
async def call(s, name, args):
    r = await s.call_tool(name, args); return "".join(c.text for c in r.content), r.isError

def plan_schemas():
    t = open(PLAN).read(); sec = t[t.index("### 3.1 Tool schemas"):t.index("### 3.2")]; blk = sec[sec.index("```json") + 7:]; blk = blk[:blk.index("\n```")]
    dec = json.JSONDecoder(); i = 0; out = []
    while True:
        m = re.search(r"\S", blk[i:])
        if not m: break
        o, j = dec.raw_decode(blk, i + m.start()); out.append(o); i = j
    return out

# the formats the OLD harness writes (harness.py, verified against a scripted run of the unchanged command line)
OLD_STATE = {"budget", "turn", "runs", "passes", "handoffs", "nudges", "cost_usd", "violations", "model", "effort"}
OLD_FINAL = {"stop_reason", "turns", "runs", "passes", "cost_usd", "edited_tensors", "final"}
OLD_TOOLCALL = {"t", "kind", "kernel", "s", "code", "out"}
OLD_REQ = {"spec", "summary", "k"}

async def main_run():
    print("Run A: budget 2, stub backend")
    d, rd, sock = start_daemon("a", 2, "stub"); pid = lambda: rpc(sock, {"op": "status"})
    pid_id = [json.loads(l)["id"] for l in open(os.path.join(EXP8, "practice/gsm8k_train.jsonl"))][:3]
    try:
        async with session(sock) as (r, w), ClientSession(r, w) as s:
            await s.initialize(); tl = (await s.list_tools()).tools
            got = sorted([{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in tl], key=lambda x: x["name"]); exp = sorted(plan_schemas(), key=lambda x: x["name"])
            check("1. tool list is exactly run_python, forward_pass, submit_final", [g["name"] for g in got] == ["forward_pass", "run_python", "submit_final"], str([g["name"] for g in got]))
            check("1b. names, descriptions and schemas equal the plan's section 3.1 JSON", got == exp, "differs from plan")
            t, e = await call(s, "run_python", {"code": "a = 5"}); t2, e2 = await call(s, "run_python", {"code": "a * 2"})
            check("2. run_python keeps a variable across calls (a*2 -> 10)", "\n10\n" in t2 and "Python run 2 of at most 300" in t2 and not e2, t2)
            check("2b. experimenter notes are appended to the result of the second call only", "NOTES FROM THE EXPERIMENTERS" in t2 and "NOTES FROM THE EXPERIMENTERS" not in t)
            before = pid(); t, e = await call(s, "run_python", {"code": "import subprocess"}); after = pid()
            check("3. a rule-matching block is refused and not counted", t.startswith("REFUSED (not run, not counted)") and after["runs"] == before["runs"] and after["violations"] == before["violations"] + 1, t[:80])
            t, e = await call(s, "run_python", {"code": "```python\nb = a + 1\nb\n```"})
            check("3b. a fenced code block is repaired and run (b -> 6), repair logged", "\n6\n" in t, t)
            t, e = await call(s, "submit_final", {"summary": "too early"})
            check("4. submit_final is refused before the budget is used", t.startswith("Not accepted yet") and not pid()["ended"], t)
            for nm, args in (("failed request (STUB_FAIL)", {"type": "generate", "problems": [pid_id[0]], "texts": ["STUB_FAIL"]}), ("activations refused", {"type": "generate", "problems": [pid_id[0]], "activations": {"x": 1}}), ("unknown problem id", {"type": "generate", "problems": ["nope"]})):
                t, e = await call(s, "forward_pass", args)
                check("5. %s: refused, did not count (passes still 0)" % nm, "did not count against your budget" in t and pid()["passes"] == 0, t[:120])
            t, e = await call(s, "forward_pass", {"type": "generate", "problems": [pid_id[0], pid_id[1]], "n": 2, "model": "both"})
            m = re.search(r"Forward pass 1 of 2 .*?Forward passes left: 1\.", t, re.S)
            check("6. forward pass 1 counts (1 of 2, 1 left)", bool(m) and pid()["passes"] == 1, t[:200])
            fpath = json.loads(t[t.index("```\n") + 4:t.rindex("\n```")])["files"]["edited"]
            t, e = await call(s, "run_python", {"code": "print(open(%r).read().count(chr(10)))" % fpath})
            check("6b. the pass result file is readable inside the kernel (4 rows)", "\n4\n" in t, t)
            t, e = await call(s, "forward_pass", {"type": "teacher_forced", "texts": "[\"hello\", \"world\"]", "return": "{\"topk\": 3}", "n": "1"})
            check("7. forward pass 2 counts (2 of 2, 0 left, 'all used' message); JSON-string args repaired", "Forward pass 2 of 2" in t and "Forward passes left: 0." in t and "All forward passes are used" in t and pid()["passes"] == 2, t[:200])
            t, e = await call(s, "forward_pass", {"type": "generate", "problems": [pid_id[0]]})
            check("8. the third request is refused at budget 2 and does not count", "all 2 forward passes are already used" in t and pid()["passes"] == 2, t[:160])
        # --- killing the client (mid-call) leaves the kernel alive
        st0 = pid(); cli = subprocess.Popen([ME, os.path.abspath(__file__), "--client", sock], start_new_session=True, stdout=subprocess.PIPE, text=True)
        cli.stdout.readline(); time.sleep(0.7); os.killpg(cli.pid, signal.SIGKILL); cli.wait()   # client + its shim, while a 3 s run_python is in flight
        async with session(sock) as (r, w), ClientSession(r, w) as s:
            await s.initialize(); t, e = await call(s, "run_python", {"code": "(a, b, y)"}); st1 = pid()
        check("9. killing the client (and shim) mid-call leaves the kernel alive with its variables", st1["kernel_pid"] == st0["kernel_pid"] and st1["kernel_alive"] and "(5, 6, 7)" in t, "%s %s" % (st0["kernel_pid"], t))
        async with session(sock) as (r, w), ClientSession(r, w) as s:
            await s.initialize(); t, e = await call(s, "submit_final", {"summary": "stub final"})
            check("10. submit_final is accepted after the budget is used", t.startswith("Final submission accepted") and pid()["ended"], t)
            t, e = await call(s, "run_python", {"code": "1"}); check("10b. calls after the end are refused", "session has ended" in t, t)
        # --- log formats
        st = json.load(open(rd + "/state.json")); fi = json.load(open(rd + "/final.json")); tc = jl(rd + "/tool_calls.jsonl"); rq = json.load(open(rd + "/requests/fwd_5.json")) if os.path.exists(rd + "/requests/fwd_5.json") else None
        reqs = sorted(os.listdir(rd + "/requests")); mc = jl(rd + "/mcp_calls.jsonl")
        check("11a. state.json has the old keys", set(st) == OLD_STATE and st["passes"] == 2 and st["budget"] == 2, str(set(st) ^ OLD_STATE))
        check("11b. final.json has the old keys, stop_reason final_answer, final text kept", set(fi) == OLD_FINAL and fi["stop_reason"] == "final_answer" and fi["final"] == "stub final" and fi["passes"] == 2, str(fi))
        check("11c. tool_calls.jsonl entries have the old keys and kind python (refused runs not logged)", tc and all(set(x) == OLD_TOOLCALL and x["kind"] == "python" and x["kernel"] is True for x in tc) and not any("subprocess" in x["code"] for x in tc), str(tc[:1]))
        fw = [json.load(open(rd + "/requests/" + f)) for f in reqs if f.endswith(".json")]
        check("11d. requests/fwd_K.json have the old keys {spec, summary, k}; only requests that ran are saved", fw and all(set(x) == OLD_REQ for x in fw) and len(fw) == 2, str(reqs))
        check("11e. final_answer.md and loop.log exist", os.path.exists(rd + "/final_answer.md") and "done: final_answer" in open(rd + "/loop.log").read())
        rep = [x for x in mc if x["repairs"]]
        check("12. mcp_calls.jsonl has every call with raw arguments, and each repair is logged", len(mc) == st["turn"] + 1 and   # +1: the call made after the session ended is logged too
 all("raw_args" in x for x in mc) and any("code fence" in "".join(x["repairs"]) for x in rep) and any("JSON string parsed" in "".join(x["repairs"]) for x in rep) and any(x["raw_args"] == {"code": "```python\nb = a + 1\nb\n```"} for x in mc), "%d calls, %d repaired" % (len(mc), len(rep)))
        # --- direct-socket repairs the MCP SDK itself would not let through
        d2, rd2, sock2 = start_daemon("a2", 2, "stub")
        try:
            a1 = rpc(sock2, {"op": "call", "name": "run_python", "arguments": "{\"code\": \"```\\nq = 3\\nq*q\\n```\"}"}); a2 = rpc(sock2, {"op": "call", "name": "forward_pass", "arguments": {"arguments": json.dumps({"type": "generate", "problems": pid_id[0]})}})
            check("12b. a whole-arguments JSON string and a wrapped 'arguments' key are repaired", "\n9\n" in a1["text"] and "Forward pass 1 of 2" in a2["text"], a1["text"][:80] + a2["text"][:80])
        finally: rpc(sock2, {"op": "shutdown"}); d2.wait(10)
    finally:
        if d.poll() is None: rpc(sock, {"op": "shutdown"})
        d.wait(10)
    time.sleep(0.5); check("13. daemon shutdown removes the socket and kills the kernel", not os.path.exists(sock) and not os.path.exists("/proc/%d" % st0["kernel_pid"]))

async def hold_run():
    print("Run B: 40-call hold (budget 2, backend local)")
    d, rd, sock = start_daemon("b", 2, "local")
    try:
        async with session(sock) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            t, e = await call(s, "forward_pass", {"type": "generate", "problems": ["x"]})
            # 2026-11-26: the local backend is implemented now (forward_local.py); an unknown problem id is refused before any GPU work
            check("14. local backend: unknown problem id -> refused, not counted", "unknown problem id" in t and rpc(sock, {"op": "status"})["passes"] == 0, t[:140])   # that call is call 1
            for i in range(2, 40): await call(s, "run_python", {"code": "%d" % i})   # calls 2..39 return at once
            st = rpc(sock, {"op": "status"}); check("15a. 39 calls in, nothing held, since == 39", st["since"] == 39 and st["held"] is None)
            task = asyncio.create_task(call(s, "run_python", {"code": "'the 40th'"})); done, _ = await asyncio.wait({task}, timeout=1.5); st = rpc(sock, {"op": "status"})
            check("15b. the 40th call is held: client has no reply and the daemon reports it held", not done and st["held"] and st["held"]["n"] == 40, str(st["held"]))
            check("15c. a held call was already executed (runs counter includes it)", st["runs"] == 39, str(st["runs"]))
            rel = rpc(sock, {"op": "release"}); done, _ = await asyncio.wait({task}, timeout=5)
            text = task.result()[0] if done else None
            check("15d. release returns the held result and unblocks the call with the same text", bool(done) and text == rel["result"] and "the 40th" in text, str(text)[:100])
            check("15e. release returns the handoff message (same text as the old harness) and resets the conversation counter", "THIS IS A RESTARTED CONVERSATION" in rel["handoff"] and "40 replies happened before" in rel["handoff"] and rpc(sock, {"op": "status"})["since"] == 0 and rpc(sock, {"op": "status"})["handoffs"] == 1)
            check("15f. releasing with nothing held is an error, not a crash", rpc(sock, {"op": "release"})["ok"] is False)
    finally:
        rpc(sock, {"op": "shutdown"}); d.wait(10)

async def client_mode(sock):
    async with session(sock) as (r, w), ClientSession(r, w) as s:
        await s.initialize(); await call(s, "run_python", {"code": "y = 7"}); print("go", flush=True); await call(s, "run_python", {"code": "import time; time.sleep(3)"})

if __name__ == "__main__":
    if "--client" in sys.argv: asyncio.run(client_mode(sys.argv[-1])); sys.exit()
    shutil.rmtree(ROOT, ignore_errors=True); os.makedirs(ROOT)
    asyncio.run(main_run()); asyncio.run(hold_run())
    bad = [n for n, ok in RES if not ok]; print("\n%d checks, %d passed, %d failed" % (len(RES), len(RES) - len(bad), len(bad)))
    print("TEST 1: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad))); sys.exit(1 if bad else 0)
