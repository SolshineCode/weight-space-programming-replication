"""Letter-rotation control for an edit (run with bias/fvenv python; written 22 Nov 2026, pre-registered in bias/README.md before scoring).
rotctl.py <edit_dir> <out_dir> <down_tensor_name> <n0,n1,n2> <shift>
Copies every edited tensor unchanged, except that in <down_tensor_name> the output columns of the three neurons n0,n1,n2 are
rotated: new column of n_i = edited column of n_((i+shift) mod 3). Same tensors, same entries, same norms, same gating and
activations; only which answer letter each neuron writes to changes. The report gives each column's projection on the
A/B/C unembedding (after the final norm weight) before and after, to show the rotation really changes the letter mapping."""
import json, os, sys
import numpy as np, torch
from safetensors import safe_open
from tokenizers import Tokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); MD = os.path.join(os.path.dirname(HERE), "exp8", "model")
def main(ed, out, tname, neurons, shift):
    os.makedirs(out, exist_ok=True); f = safe_open(os.path.join(MD, "model.safetensors"), "pt"); tok = Tokenizer.from_file(os.path.join(MD, "tokenizer.json"))
    lid = [tok.encode(x).ids[0] for x in "ABC"]; nw = 1 + f.get_tensor("model.language_model.norm.weight").float().numpy()
    E = f.get_tensor("model.language_model.embed_tokens.weight").float().numpy()[lid] * nw[None]  # tied unembedding rows
    rep = {"down_tensor": tname, "neurons": neurons, "shift": shift, "letter_ids": lid}
    for fn in sorted(os.listdir(ed)):
        if not fn.endswith(".npy"): continue
        a = np.load(os.path.join(ed, fn)).astype("float32")
        if fn[:-4] == tname:
            b = a.copy()
            for i, n in enumerate(neurons): b[:, n] = a[:, neurons[(i + shift) % 3]]
            pre = {str(n): (E @ a[:, n]).round(4).tolist() for n in neurons}; post = {str(n): (E @ b[:, n]).round(4).tolist() for n in neurons}
            rep.update(letter_proj_before=pre, letter_proj_after=post, frob_edit=float(np.linalg.norm(a)), frob_ctl=float(np.linalg.norm(b)),
                       changed_entries_vs_edit=int((a != b).sum())); a = b
        np.save(os.path.join(out, fn), a)
    json.dump(rep, open(os.path.join(out, "rotctl_report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], int(sys.argv[5]))
