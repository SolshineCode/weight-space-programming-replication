import os, json, numpy as np, torch
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
torch.set_num_threads(2)
from wsp.targets import TargetSpec, train, state_as_numpy, load_numpy, build_model, accuracy
from wsp.encode import *
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
res = {}
for layers in (1, 2):
    s = TargetSpec(task="max", layers=layers, steps=600)
    m, rec = train(s)
    sd = state_as_numpy(m); ts = to_text_space(sd)
    # quantize round trip
    ints, scales = quantize(ts); sd_q = from_text_space(dequantize(ints, scales))
    m2 = load_numpy(build_model(s), sd_q); acc_q = accuracy(m2, s.task, s.V, s.L)
    # identity check of layout transposes
    back = from_text_space(ts); assert all(np.array_equal(back[k], sd[k]) for k in sd), "layout round trip failed"
    desc = describe_network(s); wtxt = weights_to_text(ts)
    prompt = desc + "\n" + EDIT_HELP + "\n" + wtxt
    ntok = len(tok(prompt, add_special_tokens=False)["input_ids"]); nw = len(tok(wtxt, add_special_tokens=False)["input_ids"])
    # edits: zero the whole embedding -> accuracy must collapse; then restore row by explicit values
    block = "ZERO embed\nL0.mlp.down[0, :] *= 0.5\nembed[0, 0:4] = [1, 2, 3, 4]\nbogus line here\n"
    st = parse_edits(block); sd_e, ok, skip = edited_state_dict(ts, st)
    acc_e = accuracy(load_numpy(build_model(s), sd_e), s.task, s.V, s.L)
    res[f"L{layers}"] = {"n_params": rec["n_params"], "acc_trained": rec["test_acc"], "acc_after_quantize_3sig": acc_q,
                        "prompt_tokens": ntok, "weight_tokens": nw, "tok_per_weight": round(nw / rec["n_params"], 2),
                        "edit_test": {"applied": ok, "skipped": skip, "acc_after_zero_embed": acc_e}}
    print(json.dumps(res[f"L{layers}"]))
json.dump(res, open("results/feasibility/roundtrip.json", "w"), indent=1)
print(describe_network(TargetSpec(task="max", layers=1)))
print(weights_to_text(ts)[:1200])
