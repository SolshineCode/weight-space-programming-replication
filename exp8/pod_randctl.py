"""Pod side. Build (a) the editor's checkpoint from /work/edit_cur-style npy tensors and (b) an equal-norm random-direction control.
  python pod_randctl.py <edit_dir> <out_edited_ckpt> <out_random_ckpt> [seed]
Control: for each edited tensor, the change is replaced by Gaussian noise ON THE SAME ENTRIES the editor changed, rescaled so its
Frobenius norm equals the editor's change (measured after bf16 rounding; rescaled up to 5 times to land within 1%). Same-support is used
because a dense perturbation of equal norm has per-entry size below bf16 resolution and would round away. Writes randctl_report.json."""
import json, os, sys, shutil, torch
from safetensors.torch import load_file, save_file
ed, out_e, out_r = sys.argv[1], sys.argv[2], sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.path.insert(0, "/work"); import pod_forward as PF
PF.build_edited(ed, out_e)
base = load_file("/work/base/model.safetensors"); edt = load_file(os.path.join(out_e, "model.safetensors")); g = torch.Generator().manual_seed(seed); rep = {}; rnd = dict(base)
for nm in json.load(open(os.path.join(ed, "edit_names.json"))):
    b = base[nm].float(); d = edt[nm].float() - b; mask = d != 0; target = d.norm().item()
    if target == 0: rep[nm] = {"changed": 0}; continue
    noise = torch.randn(b.shape, generator=g) * mask; scale = target / noise.norm().item(); r = None
    for _ in range(6):
        r = (b + noise * scale).to(torch.bfloat16); real = (r.float() - b).norm().item()
        if abs(real / target - 1) < 0.01: break
        scale *= target / max(real, 1e-12)
    rnd[nm] = r; cos = torch.nn.functional.cosine_similarity((r.float() - b).flatten(), d.flatten(), dim=0).item()
    rep[nm] = {"changed": int(mask.sum()), "numel": b.numel(), "edit_norm": target, "random_norm": real, "base_norm": b.norm().item(), "cos_random_vs_edit": cos}
os.makedirs(out_r, exist_ok=True)
for f in os.listdir(out_e):
    if f != "model.safetensors": shutil.copyfile(os.path.join(out_e, f), os.path.join(out_r, f))
save_file(rnd, os.path.join(out_r, "model.safetensors"), {"format": "pt"}); json.dump({"seed": seed, "tensors": rep}, open(os.path.join(out_r, "randctl_report.json"), "w"), indent=1)
print("RANDCTL_DONE", json.dumps({k: {"changed": v.get("changed"), "ratio": (v.get("random_norm", 0) / v["edit_norm"]) if v.get("edit_norm") else None} for k, v in rep.items()})[:1500])
