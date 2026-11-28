"""Turn verified GLM (or other teacher) replies on TRAIN-split prompts into SFT rows (rejection sampling / STaR style).

  python -m wsp.build_distill --teacher results/distill/pilot_distill_id0.jsonl results/distill/pilot_distill_id1.jsonl \
         --sets data/sets/p16_train_id.jsonl --out data/sets/distill_id_glm53.jsonl

Keeps a teacher reply only if it passes the verifier recorded by llama_eval (ID: correct; FIX: fixed, edits applied).
Refuses any prompt id that belongs to a held-out set (data/sets/*heldout*) so the eval stays clean.
The row is the original prompt row with `answer` replaced by the teacher's final reply (reasoning is NOT kept: 16-65k tokens)."""
import argparse, glob, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--teacher", nargs="+", required=True); ap.add_argument("--sets", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--require_locate", action="store_true")
ap.add_argument("--source", default="glm-5.3")
a = ap.parse_args()
held = set()
for f in glob.glob("data/sets/*heldout*.jsonl"):
    held |= {json.loads(l)["id"] for l in open(f)}
rows = {}
for f in a.sets:
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
kept, seen, drop = [], 0, {"held_out": 0, "unknown": 0, "failed": 0, "no_final_line": 0, "not_located": 0}
for f in a.teacher:
    for l in open(f):
        t = json.loads(l); seen += 1
        if t["id"] in held: drop["held_out"] += 1; continue
        if t["id"] not in rows: drop["unknown"] += 1; continue
        ok = t["correct"] if t["kind"] == "id" else (t.get("fixed") and t.get("has_edits"))
        if not ok: drop["failed"] += 1; continue
        if t["kind"] == "id" and not t["reply"].strip().splitlines()[-1].lower().startswith("task:"):
            drop["no_final_line"] += 1; continue
        if a.require_locate and t["kind"] == "fix" and not t.get("located"): drop["not_located"] += 1; continue
        r = dict(rows[t["id"]]); r["answer"] = t["reply"].strip() + ("\n" if t["kind"] == "fix" else "")
        r["source"] = a.source; r["teacher_tokens"] = (t.get("usage") or {}).get("completion_tokens"); r["teacher_cost"] = (t.get("usage") or {}).get("cost")
        kept.append(r)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as g:
    for r in kept: g.write(json.dumps(r) + "\n")
print(json.dumps({"teacher_rows": seen, "kept": len(kept), "dropped": drop, "cost_of_kept": round(sum(r["teacher_cost"] or 0 for r in kept), 3)}))
