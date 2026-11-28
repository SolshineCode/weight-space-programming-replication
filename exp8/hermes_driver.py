"""Driver for the Exp 8 editor runs (plan docs/plans/glm53_exp8_hermes_plan.md sections 3.3, 3.4, 5.3).
Starts the CONNECT proxy and the WSP daemon (outside any sandbox), runs one agent scaffold inside bubblewrap, and keeps the run going:
  - text-only reply while passes remain  -> resume the same session with one fixed sentence (counted; 20 in a row = stop 'stalled')
  - the daemon holds the 40th call       -> kill the scaffold, release the hold, start a FRESH session whose first message is the handoff text
  - text-only reply after the last pass  -> finalize 'final_answer' (submit_final does the same inside the daemon)
  - caps: cost (from usage x --price-*), wall clock, model calls; each ends the run with its own stop_reason, tensors still scored.
Scaffolds: --scaffold claude (Claude Code via an Anthropic-compatible URL, preferred) | hermes (Hermes Agent, fallback). Same daemon, same shim, same tools.
Standard library only.   Example (stubs):  hermes_driver.py --run t --scaffold claude --model glm-5.3 --base-url https://model.test:18443 --allow model.test:18443 ...
Secrets: the model key is read from the environment (--key-env, default ANTHROPIC_AUTH_TOKEN / WSP_MODEL_API_KEY) and reaches the sandbox only by environment.
Relay mode (2026-11-26, --relay-upstream; Claude Code only): api_relay.py outside the sandbox pins the OpenRouter provider, holds the real key (the sandbox
gets a dummy), and logs the provider that served each call; the proxy then allows no CONNECT at all, and any call served by another provider stops the run."""
import argparse, json, os, re, shutil, signal, socket, subprocess, sys, time, uuid
HERE = os.path.dirname(os.path.abspath(__file__)); ISO = HERE + "/hermes_iso"; SHM = "/dev/shm/wsp_hermes"; RELAY_PORT = 8788
CONTINUE = "The session continues until all forward passes are used. Call a tool."   # plan 3.3, fixed text
def now(): return time.strftime("%Y-%m-%dT%H:%M:%S%z")

def rpc(sock, req, timeout=60):
    with socket.socket(socket.AF_UNIX) as c:
        c.settimeout(timeout); c.connect(sock); c.sendall((json.dumps(req) + "\n").encode()); b = b""
        while not b.endswith(b"\n"):
            d = c.recv(1 << 20)
            if not d: raise ConnectionError("daemon closed")
            b += d
    return json.loads(b)

class Usage:
    """Token usage seen so far, per scaffold. Claude: per assistant message id (the last event of an id wins); Hermes: the 'API call #n ... in= out=' lines of its agent.log."""
    def __init__(s): s.by_id = {}; s.done = {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0}; s.calls_done = 0
    @property
    def calls(s): return s.calls_done + len(s.by_id)
    def add_claude(s, ev):
        m = ev.get("message") or {}; u = m.get("usage") or {}
        if m.get("id"): s.by_id[m["id"]] = {"in": u.get("input_tokens") or 0, "out": u.get("output_tokens") or 0, "cache_read": u.get("cache_read_input_tokens") or 0, "cache_write": u.get("cache_creation_input_tokens") or 0}   # 'or 0': OpenRouter sends null (2026-11-26 crash)
    def total(s):
        if s.relay_tokens is not None: return dict(s.relay_tokens)
        t = dict(s.done)
        for u in s.by_id.values():
            for k in t: t[k] += u[k]
        return t
    relay_cost = None   # relay mode: OpenRouter's billed cost per call from api_relay.jsonl (Claude Code's own events carry only message_start zeros)
    relay_tokens = None
    def cost(s, a):
        if s.relay_cost is not None: return s.relay_cost
        t = s.total(); return (t["in"] * a.price_in + t["out"] * a.price_out + t["cache_read"] * a.price_cache_read + t["cache_write"] * a.price_cache_write) / 1e6

class Driver:
    def __init__(s, a):
        s.a = a; s.t0 = time.time(); s.run_dir = "%s/%s" % (a.run_root, a.run); s.sock = s.run_dir + "/sock/wsp.sock"; s.nconv = 0; s.nudges = 0; s.nudge_row = 0; s.handoffs = 0; s.infra = 0
        s.u = Usage(); s.procs = []; s.dstate = {}; s.stop = None; s.hermes_log_pos = 0; s.hermes_seen = 0
        if os.path.exists(s.run_dir): sys.exit("run dir exists: %s (choose another --run)" % s.run_dir)
        os.makedirs(s.run_dir + "/sock"); os.makedirs(s.run_dir + "/scaffold"); s.logf = open(s.run_dir + "/driver.log", "a")
    def log(s, m): s.logf.write("[%s] %s\n" % (now(), m)); s.logf.flush()
    def save(s):
        t = s.u.total(); json.dump({"scaffold": s.a.scaffold, "model": s.a.model, "conversations": s.nconv, "handoffs": s.handoffs, "nudges_total": s.nudges, "nudges_in_row": s.nudge_row, "infra_failures": s.infra,
                                    "tokens": t, "model_calls": s.u.calls, "cost_usd": round(s.u.cost(s.a), 4), "wall_s": round(time.time() - s.t0), "stop_reason": s.stop}, open(s.run_dir + "/driver_state.json", "w"), indent=1)

    # ---- helpers around the processes we start outside the sandbox
    def start_aux(s):
        al = sum([["--allow", x] for x in s.a.allow], []) + sum([["--resolve", x] for x in s.a.resolve], [])
        s.proxy = subprocess.Popen([sys.executable, ISO + "/connect_proxy.py", "--socket", s.run_dir + "/sock/proxy.sock", "--log", s.run_dir + "/proxy.jsonl"] + al, stdout=subprocess.PIPE, text=True)
        assert s.proxy.stdout.readline().startswith("READY"), "proxy did not start"
        kv = HERE + "/kvenv/bin/python"
        cmd = [kv, HERE + "/wsp_daemon.py", "--run", s.a.run, "--budget", str(s.a.budget), "--backend", s.a.backend, "--run_dir", s.run_dir + "/daemon", "--socket", s.sock, "--hold_at", str(s.a.hold_at), "--task_file", HERE + "/task_prompt_tools.txt"]
        s.daemon = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=open(s.run_dir + "/daemon.err", "w"), text=True)
        assert s.daemon.stdout.readline().startswith("READY"), "daemon did not start (see daemon.err)"
        rpc(s.sock, {"op": "account", "model": s.a.model, "effort": s.a.effort})
        s.relay = None
        if s.a.relay_upstream:
            rc = [sys.executable, ISO + "/api_relay.py", "--socket", s.run_dir + "/sock/api.sock", "--upstream", s.a.relay_upstream, "--key-env", s.a.relay_key_env, "--model", s.a.model,
                  "--log", s.run_dir + "/api_relay.jsonl"] + (["--provider-json", s.a.relay_provider_json] if s.a.relay_provider_json else []) + sum([["--expect-provider", x] for x in s.a.relay_expect_provider], [])
            s.relay = subprocess.Popen(rc, stdout=subprocess.PIPE, stderr=open(s.run_dir + "/relay.err", "w"), text=True)
            assert s.relay.stdout.readline().startswith("READY"), "relay did not start (see relay.err)"
            s.relay_pos = 0; s.u.relay_cost = 0.0; s.u.relay_tokens = {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0}; s.unbilled = []; s.log("relay pid %d -> %s, provider %s" % (s.relay.pid, s.a.relay_upstream, s.a.relay_provider_json))
        s.log("proxy pid %d, daemon pid %d" % (s.proxy.pid, s.daemon.pid))
    def stop_aux(s):
        try: rpc(s.sock, {"op": "shutdown"}, 10)
        except Exception: pass
        for p in (s.daemon, s.proxy) + ((s.relay,) if getattr(s, "relay", None) else ()):
            try: p.wait(timeout=8)
            except Exception: p.kill()
    def status(s): return rpc(s.sock, {"op": "status"})
    def kill(s, p):
        if p.poll() is None:
            try: p.kill()   # by PID: the Popen child IS bwrap (the wrappers exec), and the sandbox dies with it (pid namespace + --die-with-parent)
            except OSError: pass
            p.wait()

    # ---- one scaffold process = one conversation segment
    def launch(s, msg, new, sid):
        n = len(s.procs) + 1; pf = "%s/scaffold/msg_%03d.txt" % (s.run_dir, n); open(pf, "w").write(msg)
        out = open("%s/scaffold/out_%03d.jsonl" % (s.run_dir, n), "w"); err = open("%s/scaffold/err_%03d.txt" % (s.run_dir, n), "w")
        env = dict(os.environ)
        if s.a.scaffold == "claude":
            if s.a.relay_upstream: env["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:%d" % RELAY_PORT; env["ANTHROPIC_AUTH_TOKEN"] = "sandbox-holds-no-key"
            else: env["ANTHROPIC_BASE_URL"] = s.a.base_url; env["ANTHROPIC_AUTH_TOKEN"] = os.environ.get(s.a.key_env or "ANTHROPIC_AUTH_TOKEN", "")
            cmd = [ISO + "/run_claude_code.sh", "--run-dir", s.run_dir, "--model", s.a.model, "--prompt-file", pf, "--new" if new else "--resume", sid, "--effort", s.a.effort]
            if s.a.relay_upstream: cmd += ["--bridge", "%d:api.sock" % RELAY_PORT]
            if s.a.default_system_prompt: cmd += ["--default-system-prompt"]
            if s.a.system_prompt_file: cmd += ["--system-prompt-file", s.a.system_prompt_file]
        else:
            env["WSP_MODEL_API_KEY"] = os.environ.get(s.a.key_env or "WSP_MODEL_API_KEY", "")
            cmd = [ISO + "/run_hermes.sh", "--run-dir", s.run_dir, "--model", s.a.model, "--prompt-file", pf, "--provider", s.a.provider, "--effort", s.a.effort]
            if s.a.base_url: cmd += ["--base-url", s.a.base_url]
            if s.a.only_provider: cmd += ["--only-provider", s.a.only_provider]
            if not new: cmd += ["--resume", sid]
        if s.a.extra_ca: cmd += ["--extra-ca", s.a.extra_ca]
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env); s.procs.append(p); s.log("scaffold #%d pid %d (%s, %s)" % (n, p.pid, "new" if new else "resume", sid)); return p, "%s/scaffold/out_%03d.jsonl" % (s.run_dir, n), n

    def read_events(s, path, pos):
        evs = []
        try:
            with open(path, "rb") as f:
                f.seek(pos); data = f.read()
        except OSError: return evs, pos
        end = data.rfind(b"\n")
        if end < 0: return evs, pos
        for l in data[:end + 1].splitlines():
            try: evs.append(json.loads(l))
            except Exception: pass
        return evs, pos + end + 1
    def hermes_usage_from_log(s):
        """Hermes: 'API call #N: model=.. in=.. out=..' lines in the private agent.log; returns new (in, out) pairs since the last look."""
        p = s.run_dir + "/home/hermes_home/logs/agent.log"
        try:
            with open(p, "rb") as f: f.seek(s.hermes_log_pos); data = f.read()
        except OSError: return
        end = data.rfind(b"\n")
        if end < 0: return
        s.hermes_log_pos += end + 1
        for m in re.finditer(r"API call #(\d+): .*? in=(\d+) out=(\d+)", data[:end + 1].decode("utf8", "replace")):
            s.u.done["in"] += int(m.group(2)); s.u.done["out"] += int(m.group(3)); s.u.calls_done += 1

    def relay_bad(s):
        """New api_relay.jsonl lines since the last look; returns the first record whose serving provider was not the expected one."""
        if not getattr(s, "relay", None): return None
        try:
            with open(s.run_dir + "/api_relay.jsonl", "rb") as f: f.seek(s.relay_pos); data = f.read()
        except OSError: return None
        end = data.rfind(b"\n")
        if end < 0: return None
        s.relay_pos += end + 1
        for l in data[:end + 1].splitlines():
            try: r = json.loads(l)
            except Exception: continue
            u = r.get("usage") or {}
            s.u.relay_cost += float(u.get("cost") or 0)
            for k, f in (("in", "input_tokens"), ("out", "output_tokens"), ("cache_read", "cache_read_input_tokens"), ("cache_write", "cache_creation_input_tokens")): s.u.relay_tokens[k] += int(u.get(f) or 0)
            if not u and r.get("gen_id"): s.unbilled.append(r["gen_id"])   # cut off (handoff/kill) before the final usage arrived: priced after the run
            if r.get("provider_ok") is False: return r
        return None
    def price_unbilled(s):
        """Generations whose stream was cut off: ask OpenRouter what they cost (GET /api/v1/generation?id=), add it, record it."""
        import urllib.request
        key = os.environ.get(s.a.relay_key_env, ""); out = []
        for g in s.unbilled:
            c = None
            for _ in range(3):
                try:
                    d = json.load(urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/generation?id=" + g, headers={"Authorization": "Bearer " + key}), timeout=30))["data"]
                    c = float(d.get("total_cost") or 0); out.append({"gen_id": g, "cost": c, "provider": d.get("provider_name"), "tokens_completion": d.get("tokens_completion")}); break
                except Exception: time.sleep(10)
            if c is None: out.append({"gen_id": g, "cost": None})
            else: s.u.relay_cost += c
        s.unbilled = []; json.dump(out, open(s.run_dir + "/unbilled_priced.json", "a")); s.log("priced %d cut-off generations: %s" % (len(out), json.dumps(out)[:300]))
    def check_caps(s):
        a = s.a
        bad = s.relay_bad()
        if bad: s.log("provider mismatch: %s" % json.dumps(bad)[:400]); return "provider_mismatch"
        if time.time() - s.t0 > a.max_wall_h * 3600: return "wall_clock"
        if a.max_cost and s.u.cost(a) >= a.max_cost: return "cost_cap"
        if s.u.calls >= a.max_calls: return "model_calls"
        return None

    def segment(s, msg, new, sid):
        """Run one scaffold process until it exits, the daemon holds a call (handoff), or a cap trips. Returns (kind, info)."""
        p, outp, n = s.launch(msg, new, sid); pos = 0; text = ""; sess = sid; err = None; seen_assistant = False; last_status = 0.0
        while True:
            time.sleep(0.4)
            evs, pos = s.read_events(outp, pos)
            for e in evs:
                if s.a.scaffold == "claude":
                    if e.get("type") == "assistant": s.u.add_claude(e); seen_assistant = True
                    if e.get("type") == "result": text = e.get("result") or ""; err = bool(e.get("is_error")); sess = e.get("session_id") or sess
                else:
                    if e.get("type") in ("tool_use", "text"): seen_assistant = True
                    if e.get("type") == "system" and e.get("session_id"): sess = e["session_id"]
                    if e.get("type") == "result": text = e.get("text") or ""; sess = e.get("session_id") or sess; err = (e.get("exit_code") not in (0, None))
            if s.a.scaffold == "hermes": s.hermes_usage_from_log()
            if p.poll() is not None: break
            if time.time() - last_status > 1.0:
                last_status = time.time()
                try: st = s.status()
                except Exception as e: s.log("status failed: %r" % e); st = {}
                if st.get("ended"): s.kill(p); return "ended", {}
                if st.get("held"): s.kill(p); return "held", {}
                cap = s.check_caps()
                if cap: s.kill(p); return "cap", {"cap": cap}
        # process exited: fold the finished process's own usage numbers in (Claude: ids seen; keep them, they are already summed)
        if s.a.scaffold == "claude": s.u.calls_done += len(s.u.by_id); s.u.done = s.u.total(); s.u.by_id = {}   # fold this process's messages into the running totals
        s.hermes_usage_from_log()
        rc = p.returncode; s.log("scaffold #%d exited rc %s, text %d chars, is_error %s, session %s" % (n, rc, len(text), err, sess))
        if rc != 0 or err or (not text and not seen_assistant): return "infra", {"rc": rc, "stderr": open("%s/scaffold/err_%03d.txt" % (s.run_dir, n)).read()[-600:], "session": sess, "started": seen_assistant}
        return "text", {"text": text, "session": sess, "started": True}

    def finalize(s, reason, text=None):
        s.stop = reason; rpc(s.sock, {"op": "account", "cost": s.u.cost(s.a), "nudges": s.nudges}); r = rpc(s.sock, {"op": "finalize", "stop_reason": None if reason == "final_answer" else reason, "text": text})
        s.log("finalize %s -> %s" % (reason, r)); s.save()

    def go(s):
        a = s.a; s.start_aux(); msg = rpc(s.sock, {"op": "task"})["task"]; new = True; sid = str(uuid.uuid4()) if a.scaffold == "claude" else None; infra_row = 0; last_turn = -1
        s.log("run %s: scaffold %s model %s budget %d hold_at %d" % (a.run, a.scaffold, a.model, a.budget, a.hold_at))
        try:
            while True:
                st = s.status()
                if st["ended"]: s.stop = st["stop_reason"] or "final_answer"; break
                cap = s.check_caps()
                if cap: s.finalize(cap); break
                kind, info = s.segment(msg, new, sid); st = s.status(); rpc(s.sock, {"op": "account", "cost": s.u.cost(a), "nudges": s.nudges}); s.save()
                if st["turn"] != last_turn: s.nudge_row = 0; infra_row = 0; last_turn = st["turn"]
                if kind == "ended" or st["ended"]: s.stop = st["stop_reason"] or "final_answer"; break
                if kind == "cap": s.finalize(info["cap"]); break
                if kind == "held":   # the 40th call was executed; hand the conversation over to a fresh session
                    r = rpc(s.sock, {"op": "release"}); assert r["ok"], r; msg = r["handoff"]; new = True; s.handoffs += 1; s.nconv += 1
                    sid = str(uuid.uuid4()) if a.scaffold == "claude" else None; s.log("handoff #%d" % s.handoffs); continue
                if kind == "infra":   # our infrastructure or the provider failed: does not end the run (plan 5.4); retry the same conversation
                    infra_row += 1; s.infra += 1; s.log("infra failure %d: %s" % (infra_row, json.dumps(info)[:500]))
                    if infra_row > a.max_infra: s.finalize("infra_error"); break
                    time.sleep(min(60, 5 * infra_row))
                    if info["started"]: new = False; sid = info["session"] or sid; msg = CONTINUE   # it got going: continue THAT conversation
                    elif a.scaffold == "claude": sid = str(uuid.uuid4())                           # a failed first call leaves its session id 'in use'
                    continue
                # kind == text: a reply without a tool call
                if info["session"]: sid = info["session"]
                if st["passes"] >= a.budget or st["runs"] >= 300:   # after the last pass: the first reply without a tool call ends the run (plan 3.3)
                    s.finalize("final_answer", info["text"]); break
                s.nudges += 1; s.nudge_row += 1; s.log("text-only reply with %d/%d passes used (nudge %d, %d in a row)" % (st["passes"], a.budget, s.nudges, s.nudge_row))
                if s.nudge_row >= a.max_stalled: s.finalize("stalled", info["text"]); break
                msg = CONTINUE; new = False
        finally:   # cleanup must not depend on save() succeeding (2026-11-26: a save() exception here left proxy, daemon and relay running)
            for p in s.procs: s.kill(p)
            if getattr(s, "relay", None):
                try: s.relay_bad(); s.price_unbilled()
                except Exception as e: s.log("relay accounting failed: %r" % e)
            try: s.save()
            except Exception as e: s.log("save failed: %r" % e)
            try: s.stop_aux()
            except Exception: pass
        s.log("run over: %s" % s.stop); return s.stop

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True); ap.add_argument("--scaffold", required=True, choices=["claude", "hermes"]); ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=""); ap.add_argument("--allow", action="append", default=[], help="host:port the sandbox may reach through the proxy (the model API); none in relay mode"); ap.add_argument("--resolve", action="append", default=[])
    ap.add_argument("--budget", type=int, default=10); ap.add_argument("--backend", default="pod", choices=["pod", "stub", "local"]); ap.add_argument("--hold-at", dest="hold_at", type=int, default=40)
    ap.add_argument("--effort", default="max"); ap.add_argument("--provider", default="custom", help="hermes only"); ap.add_argument("--only-provider", default="", help="hermes/openrouter routing whitelist"); ap.add_argument("--key-env", default="")
    ap.add_argument("--system-prompt-file", default=""); ap.add_argument("--extra-ca", default=""); ap.add_argument("--run-root", default=SHM)
    ap.add_argument("--max-cost", type=float, default=25.0); ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M uncached input tokens"); ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--price-cache-read", type=float, default=0.0); ap.add_argument("--price-cache-write", type=float, default=0.0)
    ap.add_argument("--max-wall-h", type=float, default=30.0); ap.add_argument("--max-calls", type=int, default=1500); ap.add_argument("--max-stalled", type=int, default=20); ap.add_argument("--max-infra", type=int, default=6)
    ap.add_argument("--relay-upstream", default="", help="e.g. https://openrouter.ai/api (Claude Code only)"); ap.add_argument("--relay-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--relay-provider-json", default=""); ap.add_argument("--relay-expect-provider", action="append", default=[]); ap.add_argument("--default-system-prompt", action="store_true")
    a = ap.parse_args()
    if a.relay_upstream and a.scaffold != "claude": ap.error("--relay-upstream is for --scaffold claude")
    if not a.relay_upstream and not a.allow: ap.error("--allow is required unless --relay-upstream is used")
    if a.max_cost and not (a.price_in or a.price_out): print("WARNING: --max-cost set but no --price-*: cost stays 0 and the cap cannot trip", file=sys.stderr)
    d = Driver(a)
    try: print(d.go())
    except KeyboardInterrupt: d.log("interrupted"); print("interrupted")
if __name__ == "__main__": main()
