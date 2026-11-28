"""Score a gens.jsonl produced by kaggle/train_sft.py (rows: id, kind, spec, answer, reply).

  python -m wsp.score_gens --gens kaggle/runs/<run>/output/gens.jsonl --out results/sft/<run>_scores.jsonl

FIX rows are re-scored by applying the reply's edits to the shown weights, looked up by id in data/sets/<pool>_<split>_fix.jsonl.
"""
from __future__ import annotations
import argparse, glob, json, os, collections
import numpy as np
from .prompts import score_id, score_fix, spec_from_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fix_index():
    idx = {}
    for f in glob.glob(os.path.join(ROOT, "data", "sets", "*_fix.jsonl")):
        for l in open(f):
            r = json.loads(l); idx[r["id"]] = r
    return idx


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gens", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); idx = None
    rows = [json.loads(l) for l in open(a.gens)]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tally = collections.defaultdict(lambda: collections.Counter())
    with open(a.out, "w") as f:
        for r in rows:
            spec = spec_from_record({"spec": r["spec"]})
            if r["kind"] == "id":
                sc = score_id(r["reply"], spec); tally["id"]["n"] += 1; tally["id"]["correct"] += sc["correct"]
                tally["id_task"][f"{spec.task}:{'ok' if sc['correct'] else 'bad'}"] += 1
            else:
                idx = idx or fix_index(); src = idx[r["id"]]
                ts_shown = dict(np.load(src["ts_shown_npz"]))
                sc = score_fix(r["reply"], spec, ts_shown, src["acc_orig"], src["acc_shown"], src["corruption"]["tensor"])
                tally["fix"]["n"] += 1
                for k in ("fixed", "located", "has_edits"): tally["fix"][k] += int(sc[k])
                tally["fix_kind"][f"{src['corruption']['kind']}:{'ok' if sc['fixed'] else 'bad'}"] += 1
            f.write(json.dumps({"id": r["id"], "kind": r["kind"], "task": spec.task, **sc, "reply": r["reply"][:2000]}) + "\n")
    summary = {k: dict(v) for k, v in tally.items()}
    print(json.dumps(summary, indent=1)); json.dump(summary, open(a.out.replace(".jsonl", "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
