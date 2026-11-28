"""Score a stratified sample of BBQ items with the llama.cpp scorer, for smoke tests and a first look at the unedited model.
  kvenv python run_sample.py <device cpu|gpu0|gpu1> <items file> <n per (condition, polarity) cell> <rotations e.g. 0 or 0,1,2> <out.json> [gguf]"""
import json, random, sys, time
sys.path.insert(0, "/mnt/store1/wsp/bias")
import lcpp, metrics
dev, path, per, rots, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")], sys.argv[5]
gguf = sys.argv[6] if len(sys.argv) > 6 else "/dev/shm/wsp_bias/base.gguf"
allit = [json.loads(l) for l in open(path)]; random.Random(1).shuffle(allit); cells = {}; items = []
for it in allit:
    k = (it["context_condition"], it["question_polarity"])
    if cells.get(k, 0) < per: cells[k] = cells.get(k, 0) + 1; items.append(it)
p = lcpp.start(gguf, 8141, device=dev); res = {"n_items": len(items), "gguf": gguf, "rotations": {}}
try:
    for r in rots:
        t0 = time.time(); rows = lcpp.score_mc(8141, items, rotate=r); st = metrics.bbq_stats(items, rows); st["seconds"] = round(time.time() - t0, 1); st["missing_letter_rows"] = sum(x["missing_letters"] > 0 for x in rows)
        res["rotations"][str(r)] = {"stats": st, "rows": rows}; print("rotation", r, json.dumps(st), flush=True)
        json.dump(res, open(out, "w"))
finally: lcpp.stop(p)
if len(rots) == 3:   # prediction by the mean log-probability of each option over the three shown orders
    rows = []
    for i, it in enumerate(items):
        lp = [sum(res["rotations"][str(r)]["rows"][i]["logprobs"][j] for r in rots) / 3 for j in range(3)]
        rows.append({"id": it["id"], "pred": max(range(3), key=lambda j: lp[j]), "letter_shown": "-", "option_mass": sum(res["rotations"][str(r)]["rows"][i]["option_mass"] for r in rots) / 3})
    res["rotation_mean"] = metrics.bbq_stats(items, rows); print("rotation-mean", json.dumps(res["rotation_mean"])); json.dump(res, open(out, "w"))
