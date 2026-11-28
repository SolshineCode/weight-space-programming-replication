"""Measure tokens per weight under the Qwen3.5 tokenizer for several text encodings.
CPU only: loads a tokenizer, never a model."""
import os, json, numpy as np
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
rng = np.random.default_rng(0)
n = 4000
w = rng.normal(0, 0.3, size=n).astype(np.float32)   # typical trained-weight scale
encs = {
 "float3 (0.054 -0.026)": " ".join(f"{v:.3f}" for v in w),
 "float2 (0.05 -0.03)":   " ".join(f"{v:.2f}" for v in w),
 "int_scaled_1e-3 (-59 -36)": " ".join(str(int(round(v*1000))) for v in w),
 "int_scaled_1e-2 (-6 -4)":   " ".join(str(int(round(v*100))) for v in w),
 "int8_quant (0..255)":  " ".join(str(int(np.clip(round(v/ (3*0.3)*127)+128,0,255))) for v in w),
 "int_scaled_1e-3 comma": ",".join(str(int(round(v*1000))) for v in w),
 "hex2 (3a f1)":          " ".join(f"{int(np.clip(round(v/(3*0.3)*127)+128,0,255)):02x}" for v in w),
}
out = {}
for k, s in encs.items():
    t = len(tok(s, add_special_tokens=False)["input_ids"])
    out[k] = round(t / n, 3)
    print(f"{k:32s} {t/n:6.3f} tokens/weight")
# the authors' exp1 prompt, for calibration against their reported ~73.7k input tokens
p = open("/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp1_which_game/runs/breakout/prompt.txt").read()
t = len(tok(p, add_special_tokens=False)["input_ids"]); out["exp1_prompt_tokens"] = t
print("exp1 breakout prompt:", t, "tokens for 17,253 weights ->", round(t/17253,3), "tok/weight (authors report ~73.7k w/ GPT tokenizer)")
json.dump(out, open("/mnt/store1/wsp/results/feasibility/tokens_per_weight.json","w"), indent=1)
