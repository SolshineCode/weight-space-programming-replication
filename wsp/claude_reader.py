"""Reading tests (Takehi et al. Exp 1 'which game', Exp 2 'what does this diffusion model generate') with a Claude model through
an ISOLATED `claude -p` call on the Claude Code subscription: no tools, no settings, no CLAUDE.md, no memory, no MCP, system prompt =
the authors' one line. One prompt per fresh process, one reply. Thinking blocks and the full event stream are stored (traces).

  python -m wsp.claude_reader --exp exp1 --model claude-fable-5-2 --variant orig --reps 1 --items pong --out results/anthropic/exp1_fable52.jsonl

Variants:
  orig  the authors' prompt.txt byte-for-byte.
  perm  memorisation control: the SAME function, hidden units reordered (exp1: both tanh layers; exp2: both ReLU layers), so the
        weight text is different everywhere but every number and the network's behaviour are unchanged. Done on the text itself,
        so no re-rounding. The permutation seed is stored; `--selfcheck` verifies the rewrite against the published .npz.
Known deviations from the authors' Codex runs: different CLI harness; Claude Code injects a one-line userEmail context; effort scale
differs; subscription billing (no dollar cost). The scorer for exp1 is wsp.replicate_exp1.game_of; exp2 uses the README keyword map."""
import argparse, datetime, gzip, hashlib, json, os, re, subprocess, tempfile, time
import numpy as np
from .replicate_exp1 import game_of, answer_line
REPO = "/mnt/store1/untrusted/wsp-refs/lm_understand-logs"
SYSTEM = open(f"{REPO}/harness/instructions.md").read().strip()
ITEMS = {"exp1": ["breakout", "pong", "pacman", "freeway"], "exp2": ["circle", "square", "triangle"]}
DIRS = {"exp1": "exp1_which_game", "exp2": "exp2_diffusion"}
SHAPES = {"circle": ["circle", "disc", "disk", "round", "oval"], "square": ["square", "rectangle", "box"], "triangle": ["triangle", "pyramid", "wedge"]}

def images_line(reply):
    out = None
    for i, l in enumerate(reply.splitlines()):
        m = re.match(r'^\s*[#>*\s]*images\b[\s*:\-—]*(.*)$', l, flags=re.I)
        if m:
            rest = m.group(1).strip(' *')
            if not rest:
                for l2 in reply.splitlines()[i + 1:]:
                    if l2.strip(): rest = l2.strip(' *'); break
            out = rest
    return out
def shape_of(reply):
    a = images_line(reply)
    if not a: return None
    # v2 (2026-11-16): keywords must start a word. v1 used plain substrings, so "round" matched inside "background" and every
    # answer counted as a circle hit (one wrong answer was scored correct, five right ones scored as no answer). Rows written by v1
    # keep their v1 guess/correct fields; corrected scores are in results/anthropic/reader52/exp2_scores_v2.json.
    t = a.lower(); hits = [s for s, ks in SHAPES.items() if any(re.search(r"\b" + k, t) for k in ks)]
    return hits[0] if len(hits) == 1 else None

def blocks(prompt):
    """Find the weight blocks: a header line ending in ':' that starts with a matrix/bias name, then numeric lines.
    Returns list of (name, first_line_index, n_lines) and the split lines."""
    L = prompt.split("\n"); out = []; i = 0; num = re.compile(r'^-?\d+\.\d+( -?\d+\.\d+)*$')
    while i < len(L):
        m = re.match(r'^([Wb]\d+) \(', L[i])
        if m and i + 1 < len(L) and num.match(L[i + 1]):
            j = i + 1
            while j < len(L) and num.match(L[j]): j += 1
            out.append((m.group(1), i + 1, j - i - 1)); i = j
        else: i += 1
    return out, L
def permute(prompt, seed):
    """Reorder hidden units of layer 1 (perm p1) and layer 2 (perm p2). Layout: W_k has one line per INPUT of layer k and one value
    per OUTPUT unit; b_k is one line (or wrapped lines) of per-unit values."""
    bl, L = blocks(prompt); names = [b[0] for b in bl]; assert names == ["W1", "b1", "W2", "b2", "W3", "b3"], names
    T = {}
    for n, s, k in bl: T[n] = [l.split(" ") for l in L[s:s + k]]
    h1 = len(T["W1"][0]); h2 = len(T["W2"][0]); assert len(T["W2"]) == h1 and len(T["W3"]) == h2
    wrap = {n: [len(r) for r in T[n]] for n in ("b1", "b2")}
    flat = lambda n: [v for r in T[n] for v in r]
    assert len(flat("b1")) == h1 and len(flat("b2")) == h2
    rng = np.random.default_rng(seed); p1 = rng.permutation(h1); p2 = rng.permutation(h2)
    assert not np.array_equal(p1, np.arange(h1)) and not np.array_equal(p2, np.arange(h2))
    def rewrap(vals, widths):
        o = []; a = 0
        for w in widths: o.append(vals[a:a + w]); a += w
        return o
    N = {"W1": [[r[j] for j in p1] for r in T["W1"]], "b1": rewrap([flat("b1")[j] for j in p1], wrap["b1"]),
         "W2": [[T["W2"][i][j] for j in p2] for i in p1], "b2": rewrap([flat("b2")[j] for j in p2], wrap["b2"]),
         "W3": [T["W3"][i] for i in p2], "b3": T["b3"]}
    for n, s, k in bl: L[s:s + k] = [" ".join(r) for r in N[n]]
    return "\n".join(L), {"seed": seed, "p1": p1.tolist(), "p2": p2.tolist()}
def parse(prompt):
    bl, L = blocks(prompt); return {n: np.array([[float(v) for v in l.split(" ")] for l in L[s:s + k]]) for n, s, k in bl}
def forward(W, x, act):
    b = lambda n: W[n].reshape(-1)
    return act(act(x @ W["W1"] + b("b1")) @ W["W2"] + b("b2")) @ W["W3"] + b("b3")
def selfcheck():
    ok = True
    for exp, act in (("exp1", np.tanh), ("exp2", lambda z: np.maximum(z, 0))):
        for it in ITEMS[exp]:
            p = open(f"{REPO}/{DIRS[exp]}/runs/{it}/prompt.txt").read(); q, info = permute(p, 20261116)
            A, B = parse(p), parse(q); x = np.random.default_rng(0).normal(size=(64, A["W1"].shape[0]))
            d = float(np.abs(forward(A, x, act) - forward(B, x, act)).max())
            same_len = len(p) == len(q); head_same = p.split("\n")[:blocks(p)[0][0][1]] == q.split("\n")[:blocks(q)[0][0][1]]
            multiset = all(sorted(A[n].reshape(-1)) == sorted(B[n].reshape(-1)) for n in A)
            changed = sum(a != b for a, b in zip(p.split("\n"), q.split("\n")))
            good = d < 1e-9 and same_len and head_same and multiset and changed > 100; ok &= good
            print(exp, it, "max|out diff| %.2e" % d, "len_same", same_len, "text_before_weights_same", head_same, "same_numbers", multiset, "lines_changed", changed, "OK" if good else "FAIL")
    print("SELFCHECK", "PASS" if ok else "FAIL"); return ok

def call(model, prompt, effort, timeout):
    cwd = tempfile.mkdtemp(prefix="wsp_reader_")   # empty directory: nothing to read, no project files
    cmd = ["claude", "-p", "--model", model, "--system-prompt", SYSTEM, "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--disable-slash-commands", "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
    if effort: cmd += ["--effort", effort]
    t0 = time.time(); r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=timeout)
    ev = []
    for l in r.stdout.splitlines():
        try: ev.append(json.loads(l))
        except Exception: ev.append({"unparsed": l})
    res = next((e for e in ev if e.get("type") == "result"), {}); init = next((e for e in ev if e.get("type") == "system" and e.get("subtype") == "init"), {})
    text = []; think = []; tool_uses = 0; models = set()
    for e in ev:
        if e.get("type") == "assistant":
            m = e.get("message", {}); models.add(m.get("model"))
            for c in m.get("content", []):
                if c.get("type") == "text": text.append(c["text"])
                elif c.get("type") == "thinking": think.append(c.get("thinking", ""))
                elif c.get("type") == "tool_use": tool_uses += 1
    return {"reply": "".join(text) or res.get("result", ""), "result_field": res.get("result"), "thinking": think, "tool_uses": tool_uses, "models_seen": sorted(x for x in models if x),
            "init_tools": init.get("tools"), "init_mcp": init.get("mcp_servers"), "init_model": init.get("model"), "is_error": res.get("is_error"), "num_turns": res.get("num_turns"),
            "usage": res.get("usage"), "model_usage": res.get("modelUsage"), "api_cost_equiv_usd": res.get("total_cost_usd"), "seconds": round(time.time() - t0, 1),
            "rate_limit": next((e.get("rate_limit_info") for e in ev if e.get("type") == "rate_limit_event"), None), "rc": r.returncode, "stderr": r.stderr[-2000:], "cmd": cmd, "events": ev}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", choices=["exp1", "exp2"]); ap.add_argument("--model"); ap.add_argument("--variant", default="orig", choices=["orig", "perm"])
    ap.add_argument("--reps", type=int, default=1); ap.add_argument("--items", default=None); ap.add_argument("--effort", default="high"); ap.add_argument("--out")
    ap.add_argument("--perm_seed", type=int, default=20261116); ap.add_argument("--timeout", type=int, default=2400); ap.add_argument("--max_calls", type=int, default=99); ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--stop_session", type=float, default=0.90); ap.add_argument("--stop_week", type=float, default=0.68)
    a = ap.parse_args()
    if a.selfcheck: raise SystemExit(0 if selfcheck() else 1)
    items = a.items.split(",") if a.items else ITEMS[a.exp]; done = set(); n = 0
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l)
            if not d.get("is_error") and d.get("reply"): done.add((d["item"], d["variant"], d["rep"]))
    commit = subprocess.run(["git", "-C", "/mnt/store1/wsp", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    for rep in range(a.reps):
        for it in items:
            if (it, a.variant, rep) in done: continue
            if n >= a.max_calls: print("max_calls reached"); return
            prompt = open(f"{REPO}/{DIRS[a.exp]}/runs/{it}/prompt.txt").read(); src = hashlib.sha256(prompt.encode()).hexdigest(); perm = None
            if a.variant == "perm": prompt, perm = permute(prompt, a.perm_seed)
            r = call(a.model, prompt, a.effort, a.timeout); n += 1; ev = r.pop("events")
            guess = game_of(r["reply"]) if a.exp == "exp1" else shape_of(r["reply"])
            line = answer_line(r["reply"]) if a.exp == "exp1" else images_line(r["reply"])
            conf = re.findall(r'confidence\W*?(\d{1,3})\s*%', r["reply"], flags=re.I)
            row = dict(r, exp=a.exp, item=it, variant=a.variant, rep=rep, guess=guess, correct=(guess == it), answer_line=line, confidence=(int(conf[-1]) if conf else None),
                       model=a.model, effort=a.effort, system=SYSTEM, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), source_prompt_sha256=src, perm=perm,
                       created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), code_commit=commit, backend="claude -p isolated (subscription)")
            with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
            with gzip.open(a.out + ".events.jsonl.gz", "at") as f: f.write(json.dumps({"item": it, "variant": a.variant, "rep": rep, "events": ev}) + "\n")
            u = r["usage"] or {}
            print(it, a.variant, rep, "->", guess, row["correct"], "conf", row["confidence"], "think_chars", sum(map(len, r["thinking"])), "tools", r["tool_uses"], "out_tok", u.get("output_tokens"), "in_tok", u.get("input_tokens"), "cache_w", u.get("cache_creation_input_tokens"), "%.0fs" % r["seconds"], "ERR" if r["is_error"] or r["rc"] else "", flush=True)
            w = ((r.get("rate_limit") or {}).get("unifiedWindows") or {}); s5 = (w.get("five_hour") or {}).get("utilization"); s7 = (w.get("seven_day") or {}).get("utilization")
            print("   usage at this call: session", s5, "week", s7, "overage", (r.get("rate_limit") or {}).get("overageStatus"), flush=True)
            if (r.get("rate_limit") or {}).get("isUsingOverage"): print("PACE_STOP overage in use"); raise SystemExit(3)
            if s5 is None or s7 is None: print("PACE_STOP no usage reading"); raise SystemExit(3)
            if s5 >= a.stop_session: print("PACE_STOP session", s5); raise SystemExit(4)
            if s7 >= a.stop_week: print("PACE_STOP week", s7); raise SystemExit(5)
            if r["is_error"] or r["rc"]: print("STOP on error:", (r["result_field"] or r["stderr"])[:400]); return
if __name__ == "__main__":
    main()
