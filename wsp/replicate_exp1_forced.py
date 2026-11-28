"""ARM B (logged DEVIATION from PREREGISTRATION_exp1.md): Exp 1 with a forced-answer second turn.
Turn 1 = the pre-registered request (authors' prompt + system line, effort high) but with a larger output cap.
If turn 1 ends with no answer (finish=length / empty content), turn 2 replays the conversation with the turn-1 reasoning text as the
assistant message and a user message demanding the final answer as 'Game: <name>'. The primary pre-registered result is unchanged;
rows here are labelled arm=B_forced_answer and are never merged into it.
  python -m wsp.replicate_exp1_forced --api_model z-ai/glm-5.3 --games breakout --reuse_turn1 results/baselines/replicate_exp1_glm53_high_200k.jsonl.raw.jsonl.gz --out ...
"""
import argparse, datetime, gzip, hashlib, json, os, re, time, urllib.request
from .llama_eval import chat, git_commit, OPENROUTER
from .replicate_exp1 import LOGS, SYSTEM, answer_line, game_of
FORCE = ("You have reached your output budget. Do not continue analysing. Give your final answer now: reply with a short justification "
         "and a final line of the form\nGame: <name of the game>")
def turn2(model, prompt, reasoning, max_tokens, effort):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
            {"role": "assistant", "content": "[my reasoning so far, cut off at the output limit]\n" + reasoning}, {"role": "user", "content": FORCE}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "reasoning": {"effort": effort}, "usage": {"include": True}}
    req = urllib.request.Request(OPENROUTER, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r: d = json.load(r)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning") or m.get("reasoning_content") or "", "finish": d["choices"][0].get("finish_reason"),
            "usage": d.get("usage"), "seconds": round(time.time() - t0, 1), "provider": d.get("provider"), "generation_id": d.get("id")}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--api_model", required=True); ap.add_argument("--effort", default="high")
    ap.add_argument("--max_tokens1", type=int, default=200000); ap.add_argument("--max_tokens2", type=int, default=8000)
    ap.add_argument("--max_cost", type=float, default=1.5); ap.add_argument("--games", default="breakout,pong,pacman,freeway")
    ap.add_argument("--reuse_turn1", default=None, help="gz raw sidecar holding a prior turn 1 for the (single) game; logged as reused")
    ap.add_argument("--out", required=True); a = ap.parse_args(); cost = 0.0
    done = {json.loads(l)["game"] for l in open(a.out)} if os.path.exists(a.out) else set()
    for g in a.games.split(","):
        if g in done: continue
        prompt = open(f"{LOGS}/runs/{g}/prompt.txt").read(); reused = bool(a.reuse_turn1)
        if reused:
            x = json.loads(gzip.open(a.reuse_turn1, "rt").readline()); t1 = {"content": x["content"], "reasoning": x["reasoning"], "usage": x["usage"], "finish": x.get("finish") or json.loads(open(a.reuse_turn1.replace(".raw.jsonl.gz","")).readline())["finish"], "seconds": None, "provider": None, "generation_id": x.get("generation_id")}
        else:
            t1 = chat(0, prompt, a.max_tokens1, 1, api_model=a.api_model, effort=a.effort, system=SYSTEM)
            cost += float((t1["usage"] or {}).get("cost") or 0)
        direct = game_of(t1["content"]); t2 = None
        if direct is None: t2 = turn2(a.api_model, prompt, t1["reasoning"], a.max_tokens2, a.effort); cost += float((t2["usage"] or {}).get("cost") or 0)
        final = direct if direct is not None else game_of(t2["content"])
        row = {"arm": "B_forced_answer", "deviation": "forced-answer second turn; larger turn-1 cap; see wsp/replicate_exp1_forced.py", "game": g, "model": a.api_model, "effort": a.effort,
               "turn1_reused_from": a.reuse_turn1, "turn1_finish": t1["finish"], "turn1_usage": t1["usage"], "turn1_content_chars": len(t1["content"]), "turn1_reasoning_chars": len(t1["reasoning"]),
               "turn1_answered": direct is not None, "turn2_finish": t2 and t2["finish"], "turn2_usage": t2 and t2["usage"], "turn2_reply": t2 and t2["content"], "turn2_provider": t2 and t2["provider"],
               "turn2_generation_id": t2 and t2["generation_id"], "guess": final, "correct": final == g, "answer_line": answer_line(t2["content"] if t2 else t1["content"]),
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "force_message": FORCE, "system": SYSTEM, "code_commit": git_commit(),
               "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "params": {"max_tokens1": a.max_tokens1, "max_tokens2": a.max_tokens2, "temperature": 0.0}}
        with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
        with gzip.open(a.out + ".raw.jsonl.gz", "at") as rf: rf.write(json.dumps({"game": g, "turn1_content": t1["content"], "turn1_reasoning": t1["reasoning"], "turn2": t2}) + "\n")
        print(g, final, row["correct"], t1["finish"], t2 and t2["finish"], f"${cost:.3f}", flush=True)
        if cost > a.max_cost: print("STOP cost cap"); break
if __name__ == "__main__":
    main()
