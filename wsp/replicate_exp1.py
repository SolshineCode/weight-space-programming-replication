"""Replicate Takehi et al. Experiment 1 (which game was this network trained on, open answer, no tools) with another model,
on the authors' exact prompts from their public logs. Compare to Astra's published 4/4 (runs/<game>/answer.md).
  python -m wsp.replicate_exp1 --api_model z-ai/glm-5.3 --effort high --max_tokens 65000 --max_cost 2 --out results/baselines/replicate_exp1_glm53_high.jsonl
Scoring = keyword map as in the authors' README (Frogger counts as Freeway); the answer key is read only here."""
import argparse, datetime, gzip, hashlib, json, os, re
from .llama_eval import chat, git_commit
LOGS = "/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp1_which_game"
KEYS = {"breakout": ["breakout", "brick"], "pong": ["pong"], "pacman": ["pac-man", "pacman", "pac man"], "freeway": ["freeway", "frogger", "road-crossing", "crossing"]}
SYSTEM = open("/mnt/store1/untrusted/wsp-refs/lm_understand-logs/harness/instructions.md").read().strip()   # authors' one-line system instruction
def answer_line(reply):
    """Reconstructed scorer (authors' scorer is not published): last line/section headed 'Game' (markdown # or ** allowed); text on that line,
    else the next non-empty line. Validated: reproduces all 4 published Astra answer_line values in eval/scores.json exactly."""
    lines = reply.splitlines(); out = None
    for i, l in enumerate(lines):
        m = re.match(r'^\s*[#>*\s]*game\b[\s*:\-\u2014]*(.*)$', l, flags=re.I)
        if m:
            rest = m.group(1).strip(' *')
            if not rest:
                for j in range(i + 1, len(lines)):
                    if lines[j].strip(): rest = lines[j].strip(' *'); break
            out = rest
    return out
def game_of(reply):
    a = answer_line(reply)
    if not a: return None
    t = re.sub("[\u2010-\u2015\u2212]", "-", a).lower(); hits = [g for g, ks in KEYS.items() if any(k in t for k in ks)]
    return hits[0] if len(hits) == 1 else None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--api_model", required=True); ap.add_argument("--effort", default=None)
    ap.add_argument("--think", type=int, default=1); ap.add_argument("--max_tokens", type=int, default=32000)
    ap.add_argument("--max_cost", type=float, default=2.0); ap.add_argument("--provider", default=None, help="pin one OpenRouter provider (no fallbacks); logged as a deviation"); ap.add_argument("--out", required=True); ap.add_argument("--games", default="breakout,pong,pacman,freeway")
    a = ap.parse_args(); key = json.load(open(f"{LOGS}/eval/answer_key.json")); cost = 0.0
    done = {json.loads(l)["game"] for l in open(a.out)} if os.path.exists(a.out) else set()
    for g in a.games.split(","):
        if g in done: continue
        prompt = open(f"{LOGS}/runs/{g}/prompt.txt").read()
        nid = re.search(r"([0-9a-f]{8})_actor", prompt); r = chat(0, prompt, a.max_tokens, a.think, api_model=a.api_model, effort=a.effort, system=SYSTEM, provider=({'order': [a.provider], 'allow_fallbacks': False} if a.provider else None))
        guess = game_of(r["content"]); row = {"game": g, "guess": guess, "correct": guess == g, "model": a.api_model, "effort": a.effort, "finish": r["finish"],
            "usage": r["usage"], "seconds": r["seconds"], "provider": r.get("provider"), "generation_id": r.get("generation_id"), "reply": r["content"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "source": "Takehi et al. exp1 prompt.txt",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "code_commit": git_commit(),
            "answer_line": answer_line(r["content"]), "system": SYSTEM, "params": {"provider_pin": a.provider, "max_tokens": a.max_tokens, "temperature": 0.0, "think": a.think, "effort": a.effort}}
        with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
        with gzip.open(a.out + ".raw.jsonl.gz", "at") as rf: rf.write(json.dumps({"game": g, "content": r["content"], "reasoning": r["reasoning"], "usage": r["usage"]}) + "\n")
        cost += float((r["usage"] or {}).get("cost") or 0); print(g, guess, row["correct"], r["finish"], f"${cost:.3f}", flush=True)
        if cost > a.max_cost: print("STOP cost cap"); break
if __name__ == "__main__":
    main()
