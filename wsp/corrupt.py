"""Corruptions of a trained target, each with its ground-truth inverse in the edit language.

Invertible corruptions (the information is still in the shown weights): swap_rows, negate_row,
negate_col, scale_row. Destructive ones (zero_row) keep an oracle fix (the original row) for
scoring only; they are meant for RL, where any fix that restores accuracy counts.

All index arithmetic is in TEXT SPACE (inputs x outputs, integer units): see encode.py.
"""
from __future__ import annotations
import numpy as np
from .encode import quantize, dequantize, from_text_space, parse_edits, apply_edits

MATRICES = ["embed", "attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down"]
KINDS = ["swap_rows", "negate_row", "negate_col", "scale_row", "negate_tensor", "zero_row"]
INVERTIBLE = ["swap_rows", "negate_row", "negate_col", "scale_row", "negate_tensor"]


def _mats(ts):
    return [n for n in ts if ts[n].ndim == 2]


def _row_list(a_int, i):
    return "[" + ", ".join(str(int(x)) for x in a_int[i]) + "]"


def corrupt(ts: dict[str, np.ndarray], kind: str, rng: np.random.Generator):
    """Return (corrupted text-space float dict, record). The record holds the inverse edits text
    (in integer units of the CORRUPTED tensor as it will be displayed) and a one-line diagnosis."""
    new = {n: a.copy() for n, a in ts.items()}
    mats = _mats(ts)
    name = mats[rng.integers(len(mats))]
    a = new[name]; R, C = a.shape
    rec = {"kind": kind, "tensor": name, "invertible": kind != "zero_row"}
    if kind == "swap_rows":
        i, j = sorted(rng.choice(R, 2, replace=False).tolist())
        a[[i, j]] = a[[j, i]]
        rec.update(rows=[i, j])
    elif kind == "negate_row":
        i = int(rng.integers(R)); a[i] *= -1; rec.update(row=i)
    elif kind == "negate_col":
        j = int(rng.integers(C)); a[:, j] *= -1; rec.update(col=j)
    elif kind == "scale_row":
        i = int(rng.integers(R)); f = float(rng.choice([0.2, 5.0])); a[i] *= f; rec.update(row=i, factor=f)
    elif kind == "negate_tensor":
        a *= -1
    elif kind == "zero_row":
        i = int(rng.integers(R)); a[i] = 0; rec.update(row=i)
    else:
        raise ValueError(kind)
    # ground-truth inverse, written against the corrupted tensor's displayed integers
    ints_c, scales_c = quantize(new)
    ac = ints_c[name]
    if kind == "swap_rows":
        i, j = rec["rows"]
        fix = f"{name}[{i}, :] = {_row_list(ac, j)}\n{name}[{j}, :] = {_row_list(ac, i)}"
        diag = f"rows {i} and {j} of {name} are swapped"
    elif kind == "negate_row":
        fix = f"{name}[{rec['row']}, :] *= -1"; diag = f"row {rec['row']} of {name} has the wrong sign"
    elif kind == "negate_col":
        fix = f"{name}[:, {rec['col']}] *= -1"; diag = f"column {rec['col']} of {name} has the wrong sign"
    elif kind == "scale_row":
        inv = 1.0 / rec["factor"]
        fix = f"{name}[{rec['row']}, :] *= {inv:g}"; diag = f"row {rec['row']} of {name} is scaled by {rec['factor']:g}"
    elif kind == "negate_tensor":
        fix = f"{name}[:, :] *= -1"; diag = f"all of {name} has the wrong sign"
    else:  # zero_row: oracle = the original row in the corrupted tensor's units
        i = rec["row"]; orig_int = np.rint(ts[name][i] / scales_c[name]).astype(int)
        fix = f"{name}[{i}, :] = [" + ", ".join(str(int(x)) for x in orig_int) + "]"
        diag = f"row {i} of {name} is all zeros"
    rec["fix_edits"] = fix; rec["diagnosis"] = diag
    return new, rec


def state_after_edits(ts_shown: dict[str, np.ndarray], edits_text: str):
    """Apply an edits block (text) to the shown (corrupted) network -> torch-layout float state dict."""
    ints, scales = quantize(ts_shown)
    new_ints, ok, skip = apply_edits(ints, parse_edits(edits_text))
    return from_text_space({n: (new_ints[n] * scales[n]).astype(np.float32) for n in new_ints}), ok, skip


def breaking_corruption(spec, ts, rng, kinds=None, max_tries=12, max_acc=0.85, min_drop=0.10, acc_orig=None,
                        local_first=0):
    """Rejection-sample a corruption that actually breaks the target (acc <= max_acc and drop >= min_drop).
    local_first=k: the first k tries draw only row/column-level kinds (not negate_tensor), so the resulting set is not
    dominated by whole-tensor sign flips; later tries draw from all kinds.
    Returns (ts_corrupted, record, acc_corrupted, tries) or (None, None, None, tries) if none found."""
    from .targets import build_model, load_numpy, accuracy
    from .encode import from_text_space
    kinds = kinds or INVERTIBLE
    local = [k for k in kinds if k != "negate_tensor"] or kinds
    if acc_orig is None:
        acc_orig = accuracy(load_numpy(build_model(spec), from_text_space(ts)), spec.task, spec.V, spec.L)
    for t in range(1, max_tries + 1):
        pool = local if t <= local_first else kinds
        kind = pool[rng.integers(len(pool))]
        ts_c, rec = corrupt(ts, kind, rng)
        acc_c = accuracy(load_numpy(build_model(spec), from_text_space(ts_c)), spec.task, spec.V, spec.L)
        if acc_c <= max_acc and acc_orig - acc_c >= min_drop:
            rec["acc_orig"] = acc_orig; rec["acc_corrupt"] = acc_c; rec["tries"] = t
            return ts_c, rec, acc_c, t
    return None, None, None, max_tries
