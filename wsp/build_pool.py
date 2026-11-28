"""Pool verified teacher traces (ID) from several models into one SFT corpus, TRAIN prompts only.

  python -m wsp.build_pool --out data/sets/pool_id_v1.jsonl --max_per_prompt 2 \
      --teacher glm-5.3=results/distill/pilot_distill_id0.jsonl,results/distill/pilot_distill_id1.jsonl \
      --teacher openai/gpt-6-sol=results/distill/train_id_openai_sol_effortlow.jsonl \
      --teacher anthropic/opus=results/distill/train_id_anthropic_opus.jsonl \
      --sets data/sets/p16_train_id.jsonl

A teacher row is kept only if `correct` and the reply ends with a 'Task:' line. Rows on any held-out id are refused (data/sets/*heldout*).
Each output row = the original prompt row with `answer` = teacher reply, plus `source`, `teacher_cost`; at most --max_per_prompt traces per prompt
(first by teacher order given), so one verbose teacher cannot dominate. A stats JSON is written next to the output."""
import argparse, glob, json, os, collections
ap = argparse.ArgumentParser(); ap.add_argument("--teacher", action="append", required=True); ap.add_argument("--sets", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--max_per_prompt", type=int, default=2); a = ap.parse_args()
held = set()
for f in glob.glob("data/sets/*heldout*.jsonl"): held |= {json.loads(l)["id"] for l in open(f)}
rows = {}
for f in a.sets:
    for l in open(f): r = json.loads(l); rows[r["id"]] = r
per = collections.defaultdict(list); stat = collections.defaultdict(lambda: collections.Counter())
for spec in a.teacher:
    name, files = spec.split("=", 1)
    for f in files.split(","):
        if not os.path.exists(f): continue
        for l in open(f):
            t = json.loads(l); stat[name]["seen"] += 1; i = t["id"]
            if i in held: stat[name]["refused_heldout"] += 1; continue
            if i not in rows: stat[name]["unknown_id"] += 1; continue
            if not t.get("correct"): stat[name]["wrong"] += 1; continue
            rep = (t.get("reply") or "").strip()
            if not rep or not rep.splitlines()[-1].lower().startswith("task:"): stat[name]["no_final_line"] += 1; continue
            if "orchestrator note" in rep: stat[name]["orchestrator_transcribed_skipped"] += 1; continue
            if any(x["source"] == name for x in per[i]): continue
            if len(per[i]) >= a.max_per_prompt: stat[name]["over_cap"] += 1; continue
            r = dict(rows[i]); r["answer"] = rep; r["source"] = name
            r["teacher_cost"] = (t.get("usage") or {}).get("cost") if isinstance(t.get("usage"), dict) else None
            per[i].append(r); stat[name]["kept"] += 1
out = [r for i in per for r in per[i]]
with open(a.out, "w") as g:
    for r in out: g.write(json.dumps(r) + "\n")
summ = {"rows": len(out), "prompts_covered": len(per), "train_prompts": len(rows), "by_source": {k: dict(v) for k, v in stat.items()},
        "by_task": dict(collections.Counter(r["spec"]["task"] for r in out))}
json.dump(summ, open(a.out + ".stats.json", "w"), indent=1); print(json.dumps(summ))
