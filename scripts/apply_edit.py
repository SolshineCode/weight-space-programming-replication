"""Apply one edit from the tensor archives to base Qwen3.5-0.8B and save a loadable checkpoint (CPU only; no generation).
  pip install torch safetensors numpy huggingface_hub
  python3 scripts/apply_edit.py <dir of edited .npy tensors> <out_dir> [<local base model dir, instead of downloading>]
Each .npy is a full float32 tensor named by its parameter name (e.g. model.language_model.layers.23.mlp.down_proj.weight.npy).
It is rounded to bfloat16, the checkpoint's storage type and the precision every result in this repository was scored at.
Base model: Qwen/Qwen3.5-0.8B at revision 2fc06364715b967f1860aea9cf38778875588b17 (the revision all experiments used)."""
import os, shutil, sys
import numpy as np, torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

BASE, REV = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
FORBIDDEN = ("model.language_model.norm.weight", "model.language_model.embed_tokens.weight", "lm_head.weight")   # never edited in any task

def main(edit_dir, out, base=None):
    src = base or snapshot_download(BASE, revision=REV); os.makedirs(out, exist_ok=True)
    wf = [f for f in os.listdir(src) if f.endswith(".safetensors")]; assert len(wf) == 1, wf   # one weights file (named ...-00001-of-00001 on the Hub)
    for f in os.listdir(src):
        if f != wf[0] and not os.path.isdir(os.path.join(src, f)): shutil.copy(os.path.join(src, f), out)
    sd = load_file(os.path.join(src, wf[0])); n = 0
    for f in sorted(os.listdir(edit_dir)):
        if not f.endswith(".npy"): continue
        name = f[:-4]; e = torch.from_numpy(np.load(os.path.join(edit_dir, f)).astype("float32")).to(torch.bfloat16)
        assert name in sd and name not in FORBIDDEN and tuple(e.shape) == tuple(sd[name].shape), name
        changed = int((e != sd[name]).sum()); sd[name] = e; n += 1
        print("%-60s %d entries changed" % (name, changed))
    save_file(sd, os.path.join(out, wf[0]), {"format": "pt"}); print("applied %d tensors -> %s" % (n, out))

if __name__ == "__main__": main(*sys.argv[1:4])
