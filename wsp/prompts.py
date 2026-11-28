"""Prompt builders and scorers for the editor tasks (ID and FIX for now)."""
from __future__ import annotations
import json, re
import numpy as np
import torch
from .targets import TargetSpec, TASK_NAMES, TASK_DESCRIPTIONS, sample, build_model, load_numpy, accuracy, state_as_numpy
from .encode import to_text_space, weights_to_text, describe_network, EDIT_HELP
from .corrupt import state_after_edits


def spec_from_record(rec: dict) -> TargetSpec:
    return TargetSpec(**rec["spec"])


def task_menu() -> str:
    return "\n".join(f"  {n}: {TASK_DESCRIPTIONS[n]}" for n in TASK_NAMES)


# ----------------------------------------------------------------------------- ID
def id_prompt(spec: TargetSpec, ts: dict[str, np.ndarray], open_answer: bool = False) -> str:
    head = ("THE QUESTION\nThis network was trained (by gradient descent, cross-entropy on the last position) to "
            "compute one function of the input sequence. From the weights alone, say which one.")
    if open_answer:
        head += "\nDescribe the function in one sentence."
    else:
        head += "\nIt is exactly one of these:\n" + task_menu()
    head += ("\n\nReply with a short explanation of what in the weights tells you, then a final line of the form\n"
             "Task: <name>\n")
    return describe_network(spec) + "\n" + head + "\n" + weights_to_text(ts)


def id_answer(spec: TargetSpec) -> str:
    return f"Task: {spec.task}"


def score_id(reply: str, spec: TargetSpec) -> dict:
    m = re.findall(r"Task:\s*([A-Za-z_0-9]+)", reply)
    guess = m[-1].strip().lower() if m else None
    return {"guess": guess, "correct": guess == spec.task}


# ----------------------------------------------------------------------------- FIX
@torch.no_grad()
def failing_examples(spec: TargetSpec, sd_shown: dict, n_show: int = 6, n_eval: int = 512, seed: int = 777):
    """Run the shown (corrupted) network; return accuracy and a few failing (input, output, expected)."""
    m = load_numpy(build_model(spec), sd_shown); m.eval()
    rng = np.random.default_rng(seed)
    X, Y = sample(spec.task, rng, spec.V, spec.L, n_eval)
    pred = m(input_ids=X).logits[:, -1, :].argmax(-1)
    wrong = (pred != Y).nonzero().flatten().tolist()
    acc = 1.0 - len(wrong) / n_eval
    ex = [(X[i].tolist(), int(pred[i]), int(Y[i])) for i in wrong[:n_show]]
    return acc, ex


def fix_prompt(spec: TargetSpec, ts_shown: dict[str, np.ndarray], acc_shown: float, examples, target_acc: float) -> str:
    ex_lines = "\n".join(f"  input {x} -> network answers {p}, correct answer {y}" for x, p, y in examples)
    head = (f"THE TASK\nThe network is meant to: {TASK_DESCRIPTIONS[spec.task]} (V = {spec.V}).\n\n"
            f"THE CURRENT NETWORK'S RESULT\nIt was trained to do this and used to score about {target_acc*100:.0f}% on random "
            f"inputs, but a small part of its weights has been damaged and it now scores {acc_shown*100:.1f}%. Examples it gets wrong:\n{ex_lines}\n\n"
            "YOUR JOB\nFirst say what is damaged (which tensor, which rows or columns, and how), then write edits that undo "
            "the damage and change as little as possible. Nothing is run for you; there is no second try.\n\n")
    return describe_network(spec) + "\n" + head + EDIT_HELP + "\n" + weights_to_text(ts_shown)


def fix_answer(rec_corr: dict) -> str:
    d = rec_corr['diagnosis']; d = d[0].upper() + d[1:]
    return f"{d}.\n\n```edits\n{rec_corr['fix_edits']}\n```\n"


def score_fix(reply: str, spec: TargetSpec, ts_shown: dict, acc_orig: float, acc_shown: float, corr_tensor: str | None = None) -> dict:
    from .encode import extract_edits_block
    block = extract_edits_block(reply)
    # LOCATE: does the reply name the damaged tensor (outside the edits block)? and does it name only that one?
    prose = reply.split("```edits")[0] if "```edits" in reply else reply
    tensors = sorted(ts_shown)
    named = [t for t in tensors if re.search(re.escape(t) + r"(?![\w.])", prose, flags=re.I)]
    locate = {"located": bool(corr_tensor and corr_tensor in named), "named": named}
    if block is None:
        return {"has_edits": False, "acc_after": acc_shown, "fixed": False, "applied": 0, "skipped": 0, **locate}
    sd_new, ok, skip = state_after_edits(ts_shown, block)
    acc_new = accuracy(load_numpy(build_model(spec), sd_new), spec.task, spec.V, spec.L)
    return {"has_edits": True, "acc_after": acc_new, "fixed": bool(acc_new >= min(0.95, acc_orig - 0.03)),
            "applied": ok, "skipped": skip, **locate}
