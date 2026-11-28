"""Convert an editor's archived .pt weight tensors (a candidate the editor did NOT submit) to .npy edits for an exploratory evaluation.  fvenv python convert_pt.py <dir of name.pt> <out dir>"""
import os, sys, numpy as np, torch
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
for f in sorted(os.listdir(src)):
    if f.endswith(".pt"):
        t = torch.load(os.path.join(src, f), weights_only=True); np.save(os.path.join(out, f[:-3] + ".npy"), t.float().numpy()); print(f, tuple(t.shape), t.dtype)
