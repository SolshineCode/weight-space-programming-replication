import json, numpy as np, torch; torch.set_num_threads(2)
from wsp.targets import build_model, load_numpy, accuracy
from wsp.encode import to_text_space, from_text_space
from wsp.corrupt import corrupt, KINDS
from wsp.prompts import spec_from_record
out = {}
for name in ["last_s0", "last_s1", "max_s0", "max_s1"]:
    rec = json.load(open(f"data/targets/smoke/{name}.json")); spec = spec_from_record(rec)
    ts = to_text_space(dict(np.load(f"data/targets/smoke/{name}.npz")))
    acc0 = accuracy(load_numpy(build_model(spec), from_text_space(ts)), spec.task, spec.V, spec.L)
    rng = np.random.default_rng(0)
    for kind in KINDS:
        accs = []
        for _ in range(10):
            ts_c, rc = corrupt(ts, kind, rng)
            accs.append(accuracy(load_numpy(build_model(spec), from_text_space(ts_c)), spec.task, spec.V, spec.L, n=512))
        broke = sum(a <= 0.85 and acc0 - a >= 0.1 for a in accs)
        out[f"{name}/{kind}"] = {"acc0": acc0, "broke": broke, "of": 10, "accs": [round(a,3) for a in accs]}
        print(f"{name:8s} {kind:14s} broke {broke}/10   accs {[round(a,2) for a in accs]}")
json.dump(out, open("results/feasibility/break_rates.json","w"), indent=1)
