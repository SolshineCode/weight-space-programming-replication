"""Tiny target models in the Qwen3.5 family, trained on procedural sequence tasks.

CPU only. A target is a tiny Qwen3_5 decoder (hidden 8-32, 1-2 layers) that reads a
sequence of L tokens from a vocabulary of V data tokens and predicts one answer token at
the last position. Everything about a target (task, seed, config, accuracy) is recorded so
the ground truth for every editor task is known.
"""
from __future__ import annotations
import json, math, time
from dataclasses import dataclass, asdict, field
import numpy as np
import torch

torch.set_num_threads(4)

# ----------------------------------------------------------------------------- tasks
# Each task maps a sequence x (ints in [0, V)) to one answer token in [0, V).
# `induction` sequences are constructed so the last token has appeared before.

def _induction_seq(rng, V, L):
    x = rng.integers(0, V, size=L)
    q = x[-1]
    pos = [i for i in range(L - 2) if x[i] == q]
    if not pos:                      # plant q somewhere before the end
        i = int(rng.integers(0, L - 2)); x[i] = q; pos = [i]
    return x, int(x[pos[0] + 1])

TASKS = {
    "last":        lambda x, V: int(x[-1]),
    "first":       lambda x, V: int(x[0]),
    "second_last": lambda x, V: int(x[-2]),
    "max":         lambda x, V: int(x.max()),
    "min":         lambda x, V: int(x.min()),
    "mode":        lambda x, V: int(np.argmax(np.bincount(x, minlength=V))),   # ties -> smallest
    "sum_mod":     lambda x, V: int(x.sum() % V),
    "count_0":     lambda x, V: int(min((x == 0).sum(), V - 1)),
}
TASK_NAMES = sorted(TASKS) + ["induction"]

TASK_DESCRIPTIONS = {
    "last": "output the last token of the sequence",
    "first": "output the first token of the sequence",
    "second_last": "output the second-to-last token of the sequence",
    "max": "output the largest token value in the sequence",
    "min": "output the smallest token value in the sequence",
    "mode": "output the most frequent token in the sequence (smallest value on a tie)",
    "sum_mod": "output the sum of all tokens modulo V",
    "count_0": "output how many times token 0 occurs (capped at V-1)",
    "induction": "the last token q occurred earlier; output the token that followed q's first occurrence",
}


def sample(task: str, rng, V: int, L: int, n: int):
    X = np.empty((n, L), dtype=np.int64); Y = np.empty(n, dtype=np.int64)
    for i in range(n):
        if task == "induction":
            x, y = _induction_seq(rng, V, L)
        else:
            x = rng.integers(0, V, size=L); y = TASKS[task](x, V)
        X[i] = x; Y[i] = y
    return torch.from_numpy(X), torch.from_numpy(Y)


# ----------------------------------------------------------------------------- model
@dataclass
class TargetSpec:
    task: str
    seed: int = 0
    V: int = 8              # data vocabulary (answer is also in [0, V))
    L: int = 8              # sequence length
    hidden: int = 16
    layers: int = 1
    heads: int = 2
    kv_heads: int = 1
    head_dim: int = 8
    inter: int = 32
    layer_types: list = field(default_factory=lambda: ["full_attention"])
    steps: int = 1500
    batch: int = 256
    lr: float = 5e-3


def build_config(s: TargetSpec):
    from transformers import Qwen3_5TextConfig
    lt = [s.layer_types[i % len(s.layer_types)] for i in range(s.layers)]
    return Qwen3_5TextConfig(
        vocab_size=s.V, hidden_size=s.hidden, intermediate_size=s.inter,
        num_hidden_layers=s.layers, num_attention_heads=s.heads, num_key_value_heads=s.kv_heads,
        head_dim=s.head_dim, hidden_act="silu", max_position_embeddings=64,
        rms_norm_eps=1e-6, tie_word_embeddings=True, attention_bias=False,
        attn_output_gate=True, partial_rotary_factor=0.25, layer_types=lt,
        full_attention_interval=4,
        linear_num_key_heads=s.heads, linear_num_value_heads=s.heads,
        linear_key_head_dim=s.head_dim, linear_value_head_dim=s.head_dim, linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=0, use_cache=False, dtype="float32",
    )


def build_model(s: TargetSpec):
    from transformers import Qwen3_5ForCausalLM
    torch.manual_seed(s.seed)
    cfg = build_config(s)
    m = Qwen3_5ForCausalLM(cfg)
    m.float()
    return m


def state_as_numpy(m) -> dict[str, np.ndarray]:
    sd = {}
    for k, v in m.state_dict().items():
        if k.startswith("lm_head") and m.config.tie_word_embeddings:
            continue
        sd[k] = v.detach().cpu().numpy().astype(np.float32)
    return sd


def load_numpy(m, sd: dict[str, np.ndarray]):
    cur = m.state_dict()
    new = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in sd.items()}
    if m.config.tie_word_embeddings and "lm_head.weight" in cur:
        new["lm_head.weight"] = new["model.embed_tokens.weight"]
    m.load_state_dict(new, strict=True)
    return m


@torch.no_grad()
def accuracy(m, task, V, L, n=2048, seed=12345):
    rng = np.random.default_rng(seed)
    X, Y = sample(task, rng, V, L, n)
    m.eval()
    logits = m(input_ids=X).logits[:, -1, :]
    return float((logits.argmax(-1) == Y).float().mean())


def train(s: TargetSpec, log_every=0):
    """Train a tiny target from scratch on CPU. Returns (model, record)."""
    rng = np.random.default_rng(s.seed)
    m = build_model(s)
    opt = torch.optim.AdamW(m.parameters(), lr=s.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, s.steps)
    t0 = time.time(); m.train()
    for step in range(s.steps):
        X, Y = sample(s.task, rng, s.V, s.L, s.batch)
        logits = m(input_ids=X).logits[:, -1, :]
        loss = torch.nn.functional.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log_every and (step % log_every == 0 or step == s.steps - 1):
            print(f"  step {step:5d} loss {loss.item():.3f}", flush=True)
    acc = accuracy(m, s.task, s.V, s.L)
    n_params = sum(v.size for v in state_as_numpy(m).values())
    rec = {"spec": asdict(s), "n_params": int(n_params), "test_acc": acc,
           "chance": 1.0 / s.V, "train_seconds": round(time.time() - t0, 1), "final_loss": float(loss.item())}
    return m, rec


def save(m, rec, path_npz: str, path_json: str):
    np.savez(path_npz, **state_as_numpy(m))
    json.dump(rec, open(path_json, "w"), indent=1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="last"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=16); ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--layer_types", default="full_attention")
    a = ap.parse_args()
    s = TargetSpec(task=a.task, seed=a.seed, steps=a.steps, layers=a.layers, hidden=a.hidden, V=a.V, L=a.L,
                   layer_types=a.layer_types.split(","))
    m, rec = train(s, log_every=250)
    print(json.dumps({k: v for k, v in rec.items() if k != "spec"}))
    for k, v in state_as_numpy(m).items():
        print(f"  {k:55s} {str(v.shape):12s} {v.size}")
