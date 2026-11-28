"""Weights <-> text, the network description shown to the editor, and the edit language.

Conventions (the "text space"):
  * Short tensor names: embed, L<k>.attn.q / .k / .v / .o / .qn / .kn, L<k>.mlp.gate / .up / .down,
    L<k>.ln1 / .ln2, norm.
  * Every 2-D tensor is shown as (inputs x outputs): row i holds the weights from input i to every
    output unit. (PyTorch stores Linear weights as (out, in); we transpose for display and back.)
  * Each tensor is written as integers with one scale: value = integer x scale, SIG significant
    digits of the tensor's largest entry (like the reference post's Experiment 4).
  * Edit values are in the displayed integer units of that tensor (real weight = value x scale).
"""
from __future__ import annotations
import math, re
import numpy as np

SIG = 3

# ----------------------------------------------------------------------------- names
def _short(key: str) -> str:
    k = key
    if k == "model.embed_tokens.weight": return "embed"
    if k == "model.norm.weight": return "norm"
    m = re.match(r"model\.layers\.(\d+)\.(.*)\.weight$", k)
    if not m: raise KeyError(key)
    L, rest = m.group(1), m.group(2)
    table = {"self_attn.q_proj": "attn.q", "self_attn.k_proj": "attn.k", "self_attn.v_proj": "attn.v",
             "self_attn.o_proj": "attn.o", "self_attn.q_norm": "attn.qn", "self_attn.k_norm": "attn.kn",
             "mlp.gate_proj": "mlp.gate", "mlp.up_proj": "mlp.up", "mlp.down_proj": "mlp.down",
             "input_layernorm": "ln1", "post_attention_layernorm": "ln2"}
    return f"L{L}.{table[rest]}"

def _long(short: str) -> str:
    if short == "embed": return "model.embed_tokens.weight"
    if short == "norm": return "model.norm.weight"
    m = re.match(r"L(\d+)\.(.*)$", short)
    inv = {"attn.q": "self_attn.q_proj", "attn.k": "self_attn.k_proj", "attn.v": "self_attn.v_proj",
           "attn.o": "self_attn.o_proj", "attn.qn": "self_attn.q_norm", "attn.kn": "self_attn.k_norm",
           "mlp.gate": "mlp.gate_proj", "mlp.up": "mlp.up_proj", "mlp.down": "mlp.down_proj",
           "ln1": "input_layernorm", "ln2": "post_attention_layernorm"}
    return f"model.layers.{m.group(1)}.{inv[m.group(2)]}.weight"

def to_text_space(sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """state_dict (torch layout) -> {short name: array in (in x out) layout}."""
    out = {}
    for k, v in sd.items():
        s = _short(k)
        out[s] = v.T.copy() if (v.ndim == 2 and s != "embed") else v.copy()
    return out

def from_text_space(ts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for s, v in ts.items():
        k = _long(s)
        out[k] = v.T.copy() if (v.ndim == 2 and s != "embed") else v.copy()
    return out

# ----------------------------------------------------------------------------- quantize / text
def tensor_scale(a: np.ndarray, sig: int = SIG) -> float:
    m = float(np.abs(a).max())
    if m == 0: return 1.0
    return 10.0 ** (math.floor(math.log10(m)) - (sig - 1))

def quantize(ts: dict[str, np.ndarray], sig: int = SIG):
    """-> ({name: int array}, {name: scale}); dequantized = ints * scale."""
    ints, scales = {}, {}
    for n, a in ts.items():
        s = tensor_scale(a, sig); scales[n] = s
        ints[n] = np.rint(a / s).astype(np.int64)
    return ints, scales

def dequantize(ints, scales):
    return {n: (ints[n] * scales[n]).astype(np.float32) for n in ints}

def _fmt_scale(s: float) -> str:
    e = round(math.log10(s))
    return f"1e{e}" if abs(s - 10.0 ** e) < 1e-12 else f"{s:g}"

ROLE = {"embed": "token embedding (also the output layer, tied)", "attn.q": "query + gate projection",
        "attn.k": "key projection", "attn.v": "value projection", "attn.o": "attention output projection",
        "attn.qn": "query RMSNorm weights", "attn.kn": "key RMSNorm weights", "mlp.gate": "MLP gate projection",
        "mlp.up": "MLP up projection", "mlp.down": "MLP down projection", "ln1": "pre-attention RMSNorm weights",
        "ln2": "pre-MLP RMSNorm weights", "norm": "final RMSNorm weights"}

def weights_to_text(ts: dict[str, np.ndarray], sig: int = SIG) -> str:
    ints, scales = quantize(ts, sig)
    lines = ["THE WEIGHTS. Each tensor is written as integers with one scale: value = integer x scale.", ""]
    for n in ts:
        a = ints[n]; role = ROLE.get(n.split(".", 1)[1] if n.startswith("L") else n, "")
        if a.ndim == 2:
            lines.append(f"{n} ({a.shape[0]} x {a.shape[1]}), scale {_fmt_scale(scales[n])}, {role}: one line per row (row i)")
            for i in range(a.shape[0]):
                lines.append(f"{i}: " + " ".join(str(int(x)) for x in a[i]))
        else:
            lines.append(f"{n} ({a.shape[0]}), scale {_fmt_scale(scales[n])}, {role}:")
            lines.append(" ".join(str(int(x)) for x in a))
        lines.append("")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- description
def describe_network(spec) -> str:
    """THE INPUT / THE NETWORK text for a full-attention-only tiny Qwen3.5 target (spec: TargetSpec)."""
    V, L, d, nl, H, KV, hd, I = spec.V, spec.L, spec.hidden, spec.layers, spec.heads, spec.kv_heads, spec.head_dim, spec.inter
    rot = int(hd * 0.25)
    assert all(t == "full_attention" for t in spec.layer_types[:nl]), "describe_network covers full-attention layers only"
    return f"""THE INPUT
A sequence of {L} tokens x[0..{L-1}], each an integer in 0..{V-1}. Position p of token x[p] is p (0-based).

THE OUTPUT
The network produces logits over the {V} token values at the LAST position ({L-1}); the answer is argmax of those logits.

THE NETWORK (a {nl}-layer Qwen3.5-architecture decoder, width {d}, {H} attention heads of size {hd}, {KV} key/value head(s), MLP width {I})
All weight matrices are written as (inputs x outputs): row i holds the weights from input i to every output unit, so a layer computes y = x @ W.
rms(x) = x / sqrt(mean(x^2) + 1e-6). RMSNorm(x; w) = rms(x) * (1 + w) over the last axis (note the 1 +: w = 0 is the identity).
h[p] = embed[x[p]]                                  (embed: {V} x {d}, row t = the vector of token value t)
for each layer k = 0..{nl-1}:
  a = RMSNorm(h; L<k>.ln1)
  qg = a @ L<k>.attn.q                               ({d} x {2*H*hd}): for head j, columns {2*hd}*j .. {2*hd}*j+{hd-1} are its query q_j, columns {2*hd}*j+{hd} .. {2*hd}*j+{2*hd-1} are its gate g_j
  k = a @ L<k>.attn.k                                ({d} x {KV*hd}): columns {hd}*i .. {hd}*i+{hd-1} are key head i
  v = a @ L<k>.attn.v                                ({d} x {KV*hd}): columns {hd}*i .. {hd}*i+{hd-1} are value head i
  q_j = RMSNorm(q_j; L<k>.attn.qn), k_i = RMSNorm(k_i; L<k>.attn.kn)   (per head, over the {hd} head dims)
  rotary on the first {rot} dims of each q_j and k_i at position p: (u, w) -> (u cos p - w sin p, w cos p + u sin p), the other dims unchanged
  query head j uses key/value head floor(j / {H // KV})
  att_j[p] = sum over p' <= p of softmax_p'( q_j[p] . k[p'] / sqrt({hd}) ) * v[p']        (causal: only positions <= p)
  o = concat_j( att_j * sigmoid(g_j) )                 ({H*hd} values: head j at columns {hd}*j .. {hd}*j+{hd-1})
  h = h + o @ L<k>.attn.o                             ({H*hd} x {d})
  a = RMSNorm(h; L<k>.ln2)
  h = h + ( silu(a @ L<k>.mlp.gate) * (a @ L<k>.mlp.up) ) @ L<k>.mlp.down     (gate, up: {d} x {I}; down: {I} x {d}; silu(z) = z * sigmoid(z))
logits = RMSNorm(h[{L-1}]; norm) @ embed^T                 ({V} logits; the output layer is the embedding, tied)
"""

# ----------------------------------------------------------------------------- edit language
EDIT_HELP = """EDIT FORMAT (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment). The statements below only show the syntax, on made-up tensors T and T2; use the real tensor names of the network shown:

```edits
T[2, 0:4] = [12, -5, 0, 7]   # explicit values along one range (as many values as the range has entries)
T[3, :] = 0                  # fill: row 3, all columns (a:b is half-open; ':' alone = the whole axis)
T2[5, 1] = 40                # one entry: row 5, column 1
T[:, 3] *= 0.5               # scale a block (also += and -=)
T2[2] -= 10                  # one entry of a 1-D tensor
ZERO T                       # set a whole tensor to 0
```
Values are in the displayed integer units of that tensor (real weight = value x the tensor's scale). Statements apply in order to the network shown; a later statement overwrites an earlier one. Only the LAST edits block of a reply is read. A statement that names a tensor the network does not have, or that cannot be read, is skipped.
"""

_IDX = r"(?:-?\d+|-?\d*\s*:\s*-?\d*)"
_STMT = re.compile(rf"^\s*([A-Za-z][\w.]*)\s*\[\s*({_IDX})\s*(?:,\s*({_IDX})\s*)?\]\s*(=|\*=|\+=|-=)\s*(.+?)\s*$")
_ZERO = re.compile(r"^\s*ZERO\s+([A-Za-z][\w.]*)\s*$")

def extract_edits_block(reply: str) -> str | None:
    blocks = re.findall(r"```edits\s*\n(.*?)```", reply, flags=re.S)
    return blocks[-1] if blocks else None

def _slice(s: str):
    s = s.strip()
    if ":" not in s: return int(s)
    a, b = s.split(":"); return slice(int(a) if a.strip() else None, int(b) if b.strip() else None)

def parse_edits(block: str):
    """-> list of (name, index_tuple_or_None, op, value) ; op 'ZERO' has index None."""
    out = []
    for raw in block.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip(): continue
        m = _ZERO.match(line)
        if m: out.append((m.group(1), None, "ZERO", None)); continue
        m = _STMT.match(line)
        if not m: out.append(("?", None, "SKIP", raw)); continue
        name, i0, i1, op, val = m.groups()
        idx = (_slice(i0),) if i1 is None else (_slice(i0), _slice(i1))
        v = val.strip()
        try:
            if v.startswith("["):
                value = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", v)]
            else:
                value = float(v)
        except ValueError:
            out.append(("?", None, "SKIP", raw)); continue
        out.append((name, idx, op, value))
    return out

def apply_edits(ints: dict[str, np.ndarray], stmts, max_abs: float = 1e6):
    """Apply parsed statements to integer-unit arrays (copied). Returns (new_ints, n_applied, n_skipped)."""
    new = {n: a.astype(np.float64).copy() for n, a in ints.items()}
    ok = skip = 0
    for name, idx, op, value in stmts:
        if op == "SKIP" or name not in new: skip += 1; continue
        a = new[name]
        try:
            if op == "ZERO": a[...] = 0; ok += 1; continue
            if len(idx) != a.ndim: skip += 1; continue
            target = a[idx]
            if isinstance(value, list):
                if op != "=" or np.size(target) != len(value): skip += 1; continue
                a[idx] = np.asarray(value, np.float64).reshape(np.shape(target))
            elif op == "=": a[idx] = value
            elif op == "*=": a[idx] = target * value
            elif op == "+=": a[idx] = target + value
            elif op == "-=": a[idx] = target - value
            ok += 1
        except (IndexError, ValueError):
            skip += 1
    for n in new: new[n] = np.clip(new[n], -max_abs, max_abs)
    return new, ok, skip

def edited_state_dict(ts_ref: dict[str, np.ndarray], stmts, sig: int = SIG):
    """Full pipeline: reference text-space weights -> quantize -> apply edits -> torch-layout float state dict."""
    ints, scales = quantize(ts_ref, sig)
    new_ints, ok, skip = apply_edits(ints, stmts)
    return from_text_space({n: (new_ints[n] * scales[n]).astype(np.float32) for n in new_ints}), ok, skip
