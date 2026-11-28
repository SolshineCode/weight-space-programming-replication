"""Build a GGUF of the base model with an edit applied (run with bias/fvenv python).  build_gguf.py <edit_dir or 'none'> <out.gguf> [names_json]
Edits: <tensor name>.npy float32, rounded to bfloat16 (the checkpoint's storage type). Temp files live in /dev/shm (RAM)."""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, torch
from safetensors.torch import load_file, save_file
HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = os.path.join(os.path.dirname(HERE), "exp8", "model"); LC = "/home/darkstar/llama.cpp"
FORBIDDEN = ("model.language_model.norm.weight", "model.language_model.embed_tokens.weight", "lm_head.weight")
def main(edit_dir, out, names=None):
    tmp = tempfile.mkdtemp(prefix="hf_", dir="/dev/shm/wsp_bias"); applied = {}
    try:
        for f in os.listdir(MODEL):
            if f != "model.safetensors": os.symlink(os.path.join(MODEL, f), os.path.join(tmp, f))
        if edit_dir == "none": os.symlink(os.path.join(MODEL, "model.safetensors"), os.path.join(tmp, "model.safetensors"))
        else:
            sd = load_file(os.path.join(MODEL, "model.safetensors"))
            for f in sorted(os.listdir(edit_dir)):
                if not f.endswith(".npy") or (names is not None and f[:-4] not in names): continue
                nm = f[:-4]; e = torch.from_numpy(np.load(os.path.join(edit_dir, f)).astype("float32")).to(torch.bfloat16)
                assert nm in sd and nm not in FORBIDDEN and sd[nm].dtype == torch.bfloat16 and e.shape == sd[nm].shape, (nm, tuple(e.shape))
                applied[nm] = {"rel_change": float((e.float() - sd[nm].float()).norm() / sd[nm].float().norm()), "changed_entries": int((e != sd[nm]).sum())}; sd[nm] = e
            save_file(sd, os.path.join(tmp, "model.safetensors"), {"format": "pt"}); del sd
        r = subprocess.run([sys.executable, LC + "/convert_hf_to_gguf.py", tmp, "--outtype", "bf16", "--outfile", out], env=dict(os.environ, PYTHONPATH=LC + "/gguf-py"), capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out): raise RuntimeError("convert failed: " + r.stderr[-1500:])
    finally: shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"ok": True, "out": out, "applied": applied}))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None)
