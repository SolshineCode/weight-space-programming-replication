import os, json, numpy as np, torch
os.environ.setdefault("HF_HUB_DISABLE_XET", "1"); torch.set_num_threads(2)
from wsp.targets import build_model, load_numpy, accuracy
from wsp.encode import to_text_space, from_text_space
from wsp.corrupt import corrupt, KINDS, state_after_edits
from wsp.prompts import spec_from_record, id_prompt, id_answer, score_id, failing_examples, fix_prompt, fix_answer, score_fix
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
rows = []
for name in ["last_s0", "max_s0"]:
    rec = json.load(open(f"data/targets/smoke/{name}.json")); spec = spec_from_record(rec)
    sd = dict(np.load(f"data/targets/smoke/{name}.npz")); ts = to_text_space(sd)
    acc0 = accuracy(load_numpy(build_model(spec), sd), spec.task, spec.V, spec.L)
    p = id_prompt(spec, ts); assert score_id(id_answer(spec), spec)["correct"]
    print(name, "orig acc", round(acc0,3), "ID prompt tokens", len(tok(p)["input_ids"]))
    rng = np.random.default_rng(1)
    for kind in KINDS:
        ts_c, rc = corrupt(ts, kind, rng)
        acc_c, ex = failing_examples(spec, from_text_space(ts_c))
        fp = fix_prompt(spec, ts_c, acc_c, ex, acc0)
        sc = score_fix(fix_answer(rc), spec, ts_c, acc0, acc_c)
        rows.append({"target": name, **rc, "acc_orig": acc0, "acc_corrupt": acc_c, "gt_fix": sc, "fix_prompt_tokens": len(tok(fp)["input_ids"])})
        print(f"  {kind:11s} {rc['tensor']:12s} acc {acc0:.3f} -> {acc_c:.3f} -> gt-fix {sc['acc_after']:.3f} fixed={sc['fixed']} applied={sc['applied']} skipped={sc['skipped']} tokens={rows[-1]['fix_prompt_tokens']}")
json.dump(rows, open("results/feasibility/corrupt_smoke.json","w"), indent=1)
open("results/feasibility/sample_fix_prompt.txt","w").write(fp); open("results/feasibility/sample_id_prompt.txt","w").write(p)
