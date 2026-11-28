"""Derive a run script from kaggle/train_sft.py by overriding the config constants.
  python kaggle/make_run.py --name wsp-sft-id-v1 --train sets/p16_train_id.jsonl --eval sets/p16_heldout_id.jsonl --epochs 2 --max_eval 32
Prints the path of the derived script (kaggle/derived/<name>.py)."""
import argparse, os, re
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--train", required=True); ap.add_argument("--eval", required=True)
ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--max_eval", type=int, default=16)
ap.add_argument("--max_len", type=int, default=12288); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--lora_r", type=int, default=32); ap.add_argument("--grad_accum", type=int, default=8)
ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B")
a = ap.parse_args()
src = open(os.path.join(os.path.dirname(__file__), "train_sft.py")).read()
def setc(s, key, val):
    pat = re.compile(rf"^{key}\s*=.*$", re.M); assert pat.search(s), key
    return pat.sub(f"{key} = {val!r}" if isinstance(val, str) else f"{key} = {val}", s, count=1)
src = setc(src, "RUN_NAME", a.name)
src = setc(src, "TRAIN_FILES", a.train.split(","))
src = setc(src, "EVAL_FILES", a.eval.split(","))
src = setc(src, "EPOCHS", a.epochs); src = setc(src, "MAX_EVAL", a.max_eval); src = setc(src, "MAX_LEN", a.max_len)
src = setc(src, "LR", a.lr); src = setc(src, "LORA_R", a.lora_r); src = setc(src, "GRAD_ACCUM", a.grad_accum)
src = setc(src, "BASE_MODEL", a.base)
out = os.path.join(os.path.dirname(__file__), "derived", a.name + ".py"); os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w").write(src); print(out)
