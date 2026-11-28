"""Build prompt/answer sets from a target pool.

  python -m wsp.build_sets --pool p16 --split train --seeds 0-31  --kinds id,fix --fix_per_target 2
  python -m wsp.build_sets --pool p16 --split heldout --seeds 32-39 --kinds id,fix --fix_per_target 1

Writes data/sets/<pool>_<split>_<kind>.jsonl; FIX rows also save the shown (corrupted) weights to
data/sets/<pool>_<split>_fix_npz/<id>.npz so a scorer can re-apply the model's edits.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, torch
from .targets import build_model, load_numpy, accuracy
from .encode import to_text_space, from_text_space
from .corrupt import breaking_corruption, INVERTIBLE, KINDS
from .prompts import spec_from_record, id_prompt, id_answer, failing_examples, fix_prompt, fix_answer
from .gen_targets import _parse_seeds, ROOT

torch.set_num_threads(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--seeds", required=True); ap.add_argument("--kinds", default="id,fix")
    ap.add_argument("--fix_per_target", type=int, default=1); ap.add_argument("--fix_kinds", default=",".join(INVERTIBLE))
    ap.add_argument("--tasks", default=""); ap.add_argument("--min_acc", type=float, default=0.95)
    ap.add_argument("--local_first", type=int, default=0, help="first k corruption tries avoid negate_tensor")
    a = ap.parse_args()
    pdir = os.path.join(ROOT, "data", "targets", a.pool); sdir = os.path.join(ROOT, "data", "sets"); os.makedirs(sdir, exist_ok=True)
    seeds = set(_parse_seeds(a.seeds)); kinds = a.kinds.split(",")
    names = sorted(f[:-5] for f in os.listdir(pdir) if f.endswith(".json") and f != "config.json")
    out = {k: open(os.path.join(sdir, f"{a.pool}_{a.split}_{k}.jsonl"), "w") for k in kinds}
    npz_dir = os.path.join(sdir, f"{a.pool}_{a.split}_fix_npz"); os.makedirs(npz_dir, exist_ok=True)
    stats = {"targets": 0, "skipped_low_acc": 0, "id": 0, "fix": 0, "fix_failed_to_break": 0, "fix_kinds": {}}
    for name in names:
        rec = json.load(open(os.path.join(pdir, name + ".json")))
        if rec["spec"]["seed"] not in seeds: continue
        if a.tasks and rec["spec"]["task"] not in a.tasks.split(","): continue
        if rec["test_acc"] < a.min_acc: stats["skipped_low_acc"] += 1; continue
        stats["targets"] += 1
        spec = spec_from_record(rec); sd = dict(np.load(os.path.join(pdir, name + ".npz"))); ts = to_text_space(sd)
        acc0 = accuracy(load_numpy(build_model(spec), sd), spec.task, spec.V, spec.L)
        if "id" in kinds:
            row = {"id": f"{a.pool}/{name}/id", "kind": "id", "spec": rec["spec"], "prompt": id_prompt(spec, ts), "answer": id_answer(spec)}
            out["id"].write(json.dumps(row) + "\n"); stats["id"] += 1
        if "fix" in kinds:
            rng = np.random.default_rng(hash((name, a.split)) % (2**32))
            for j in range(a.fix_per_target):
                ts_c, rc, acc_c, tries = breaking_corruption(spec, ts, rng, kinds=a.fix_kinds.split(","), acc_orig=acc0, local_first=a.local_first)
                if ts_c is None: stats["fix_failed_to_break"] += 1; continue
                acc_shown, ex = failing_examples(spec, from_text_space(ts_c))
                rid = f"{name}_fix{j}"; np.savez(os.path.join(npz_dir, rid + ".npz"), **{k: v for k, v in ts_c.items()})
                row = {"id": f"{a.pool}/{rid}", "kind": "fix", "spec": rec["spec"], "corruption": rc,
                       "acc_orig": acc0, "acc_shown": acc_shown, "ts_shown_npz": os.path.join(npz_dir, rid + ".npz"),
                       "prompt": fix_prompt(spec, ts_c, acc_shown, ex, acc0), "answer": fix_answer(rc)}
                out["fix"].write(json.dumps(row) + "\n"); stats["fix"] += 1; stats["fix_kinds"][rc["kind"]] = stats["fix_kinds"].get(rc["kind"], 0) + 1
        print(name, json.dumps(stats), flush=True)
    for f in out.values(): f.close()
    json.dump(stats, open(os.path.join(sdir, f"{a.pool}_{a.split}_stats.json"), "w"), indent=1)
    print("DONE", json.dumps(stats))


if __name__ == "__main__":
    main()
