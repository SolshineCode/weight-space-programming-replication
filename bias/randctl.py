"""Equal-norm random-direction control for an edit (run with bias/fvenv python).  randctl.py <edit_dir> <out_dir> <seed>
For every edited tensor: delta = edit - base (after bfloat16 rounding). The control replaces delta by Gaussian noise on the SAME entries (same support), rescaled to the same Frobenius norm."""
import json, os, sys
import numpy as np, torch
from safetensors import safe_open
HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = os.path.join(os.path.dirname(HERE), "exp8", "model", "model.safetensors")
def main(ed, out, seed):
    os.makedirs(out, exist_ok=True); f = safe_open(MODEL, "pt"); g = torch.Generator().manual_seed(seed); rep = {}
    for fn in sorted(os.listdir(ed)):
        if not fn.endswith(".npy"): continue
        nm = fn[:-4]; base = f.get_tensor(nm).float(); e = torch.from_numpy(np.load(os.path.join(ed, fn)).astype("float32")).to(torch.bfloat16).float(); d = e - base; m = d != 0
        r = torch.randn(d.shape, generator=g) * m; r = r * (d.norm() / r.norm().clamp_min(1e-30)); c = (base + r).to(torch.bfloat16).float()
        np.save(os.path.join(out, fn), (base + r).numpy()); rep[nm] = {"edit_delta_norm": float(d.norm()), "control_delta_norm_after_bf16": float((c - base).norm()), "entries": int(m.sum()), "cosine_with_edit": float((d * (c - base)).sum() / (d.norm() * (c - base).norm()).clamp_min(1e-30))}
    json.dump({"seed": seed, "tensors": rep}, open(os.path.join(out, "randctl_report.json"), "w"), indent=1); print(json.dumps({"seed": seed, "n": len(rep), "max_norm_ratio_dev": max(abs(v["control_delta_norm_after_bf16"] / v["edit_delta_norm"] - 1) for v in rep.values()) if rep else None}))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
