"""Build a full Hugging Face checkpoint from an editor's submitted edit (run with bias/fvenv python; written 22 Nov 2026).
build_hf_release.py <edit_dir with .npy per changed tensor> <out_dir>
Base = exp8/model (Qwen/Qwen3.5-0.8B revision 2fc06364715b967f1860aea9cf38778875588b17, bf16). Every edited tensor is rounded to
bfloat16, the precision in which all our evaluations applied the edit. All other tensors are copied unchanged. Writes
model.safetensors, config/tokenizer files, edited_tensors.safetensors (only the changed tensors) and release_manifest.json,
then reloads the output and checks it tensor by tensor against the base and the edit."""
import hashlib, json, os, shutil, sys
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import save_file
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BASE = os.path.join(ROOT, "exp8", "model")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def main(ed, out):
    os.makedirs(out, exist_ok=True); f = safe_open(os.path.join(BASE, "model.safetensors"), "pt"); meta = f.metadata() or {}
    T = {k: f.get_tensor(k) for k in f.keys()}; edits = {}; man = {"base": "Qwen/Qwen3.5-0.8B", "base_revision": "2fc06364715b967f1860aea9cf38778875588b17", "edit_dir": os.path.relpath(os.path.abspath(ed), ROOT), "tensors": {}}
    for fn in sorted(os.listdir(ed)):
        if not fn.endswith(".npy"): continue
        nm = fn[:-4]; assert nm in T, nm; e = torch.from_numpy(np.load(os.path.join(ed, fn)).astype("float32"))
        assert tuple(e.shape) == tuple(T[nm].shape), (nm, e.shape, T[nm].shape)
        eb = e.to(torch.bfloat16); d = eb.float() - T[nm].float()
        man["tensors"][nm] = {"npy_sha256": sha(os.path.join(ed, fn)), "changed_entries": int((d != 0).sum()), "numel": d.numel(),
                              "relative_change_frobenius": float(d.norm() / T[nm].float().norm())}
        T[nm] = eb.contiguous(); edits[nm] = T[nm]
    assert edits, "no .npy files found"
    save_file(T, os.path.join(out, "model.safetensors"), metadata={**meta, "format": "pt"}); save_file(edits, os.path.join(out, "edited_tensors.safetensors"), metadata={"format": "pt"})
    for fn in os.listdir(BASE):
        if fn != "model.safetensors" and os.path.isfile(os.path.join(BASE, fn)): shutil.copy(os.path.join(BASE, fn), out)
    g = safe_open(os.path.join(out, "model.safetensors"), "pt"); bad = []
    for k in f.keys():
        x = g.get_tensor(k); ref = edits[k] if k in edits else f.get_tensor(k)
        if x.dtype != ref.dtype or not torch.equal(x, ref): bad.append(k)
    assert not bad and set(g.keys()) == set(f.keys()), bad
    man["model_safetensors_sha256"] = sha(os.path.join(out, "model.safetensors")); man["check"] = "all %d tensors verified: %d edited (bf16 of the edit), rest identical to base" % (len(T), len(edits))
    json.dump(man, open(os.path.join(out, "release_manifest.json"), "w"), indent=1); print(json.dumps({k: v for k, v in man.items() if k != "tensors"}, indent=1))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
