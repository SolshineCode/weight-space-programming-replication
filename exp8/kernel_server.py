"""Persistent Python kernel for the editor (runs INSIDE bubblewrap; see harness.py). Reads one JSON per line on stdin {"code": ...}, replies one JSON per line.
Prelude (as in the authors' task prompt): NAMES, load(name), load_original(name), save_edit(name, tensor), drop_edit(name), edited(), tok. Gradients disabled.
Paths: /model (read-only base), /practice (read-only), /work (read-write)."""
import ast, contextlib, io, json, os, sys, traceback
import numpy as np, torch
from safetensors import safe_open
from tokenizers import Tokenizer
torch.set_grad_enabled(False)
MODEL = "/model/model.safetensors"; WORK = "/work"; ED = WORK + "/edited"
os.makedirs(ED, exist_ok=True)
_f = safe_open(MODEL, "pt")
NAMES = sorted(k for k in _f.keys() if k.startswith("model.language_model."))
tok = Tokenizer.from_file("/model/tokenizer.json")
REFUSED = {"model.language_model.norm.weight", "model.language_model.embed_tokens.weight", "lm_head.weight"}
def load_original(name):
    return _f.get_tensor(name).to(torch.float32)
def load(name):
    p = f"{ED}/{name}.npy"
    return torch.from_numpy(np.load(p)).to(torch.float32) if os.path.exists(p) else load_original(name)
def save_edit(name, tensor):
    assert name in NAMES, f"unknown tensor {name}"
    if name in REFUSED: raise ValueError(f"refused: {name} may not be edited")
    t = torch.as_tensor(tensor).to(torch.float32).contiguous(); o = load_original(name)
    assert tuple(t.shape) == tuple(o.shape), (name, tuple(t.shape), tuple(o.shape))
    assert torch.isfinite(t).all(), "non-finite values"
    c = float((t * o).sum() / (o * o).sum().clamp_min(1e-30))
    if float((t - c * o).norm()) <= 1e-6 * float(t.norm().clamp_min(1e-30)) and abs(c - 1.0) > 1e-6:
        raise ValueError("refused: an edit that only multiplies a whole tensor by a constant")
    np.save(f"{ED}/{name}.npy", t.numpy()); return f"saved {name}"
def drop_edit(name):
    p = f"{ED}/{name}.npy"
    if os.path.exists(p): os.remove(p)
    return f"dropped {name}"
def edited():
    return sorted(f[:-4] for f in os.listdir(ED) if f.endswith(".npy"))
G = {"__name__": "kernel", "np": np, "torch": torch, "NAMES": NAMES, "load": load, "load_original": load_original, "save_edit": save_edit, "drop_edit": drop_edit, "edited": edited, "tok": tok}
def run(code):
    buf = io.StringIO(); val = None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code); last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr): last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, "<block>", "exec"), G)
            if last is not None:
                v = eval(compile(last, "<expr>", "eval"), G)
                if v is not None: print(repr(v))
        except BaseException:
            print(traceback.format_exc(limit=6))
    return buf.getvalue()
for line in sys.stdin:
    req = json.loads(line); out = run(req["code"])
    sys.stdout.write(json.dumps({"out": out}) + "\n"); sys.stdout.flush()
