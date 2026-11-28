# WSP editor SFT: LoRA fine-tune of Qwen3.5-0.8B on weight-space-programming prompts.
# Runs on Kaggle (T4, fp16 autocast over fp32 master weights) or any CUDA box. ASCII only.
import os, subprocess, sys, json, time, math
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

RUN_NAME   = "wsp-sft-smoke"
DATA_REPO  = "DarkStarDeleeuw/wsp-sets"            # private HF dataset (agent account)
TRAIN_FILES = ["sets/smoke_test_id.jsonl", "sets/smoke_test_fix.jsonl"]
EVAL_FILES  = ["sets/smoke_test_id.jsonl"]        # generated after training, scored locally
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
MAX_LEN    = 12288
EPOCHS     = 1
LR         = 2e-4
LORA_R     = 32
GRAD_ACCUM = 8
MAX_EVAL   = 8
GEN_TOKENS = 512
PUSH_REPO  = "DarkStarDeleeuw/wsp-editor-" + RUN_NAME
HF_TOKEN   = "INJECT_HF_TOKEN"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("./out_" + RUN_NAME)
os.makedirs(OUT, exist_ok=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.0", "peft", "accelerate", "huggingface_hub"], check=False)
# Kaggle ships torchao 0.10, which peft refuses to import (ImportError at get_peft_model); we do not use it.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"], check=False, timeout=300)
except Exception as e:
    print("fla install skipped:", e)

import torch, transformers
# ---- memory: query-chunked, checkpointed SDPA (T4 has no flash kernel; 11k x 11k fp32 scores OOM)
import torch.nn.functional as _F
from torch.utils.checkpoint import checkpoint as _ckpt
_orig_sdpa = _F.scaled_dot_product_attention
def _chunked_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw):
    Lq, Lk = q.shape[-2], k.shape[-2]
    if Lq <= 2048 or Lq != Lk:
        return _orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, **kw)
    C = 1024; outs = []
    for s in range(0, Lq, C):
        e = min(s + C, Lq)
        if attn_mask is not None:
            m = attn_mask[..., s:e, :e]
        elif is_causal:
            m = torch.ones(e - s, e, dtype=torch.bool, device=q.device).tril(diagonal=s)
        else:
            m = None
        f = lambda qc, kc, vc, mc: _orig_sdpa(qc, kc, vc, attn_mask=mc, dropout_p=dropout_p, scale=scale, enable_gqa=enable_gqa)
        if torch.is_grad_enabled() and q.requires_grad:
            outs.append(_ckpt(f, q[..., s:e, :], k[..., :e, :], v[..., :e, :], m, use_reentrant=False))
        else:
            outs.append(f(q[..., s:e, :], k[..., :e, :], v[..., :e, :], m))
    return torch.cat(outs, dim=-2)
_F.scaled_dot_product_attention = _chunked_sdpa
torch.nn.functional.scaled_dot_product_attention = _chunked_sdpa
from huggingface_hub import hf_hub_download, HfApi
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
print("torch", torch.__version__, "transformers", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
dev = "cuda"
bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("bf16 supported:", bf16_ok)

def load_rows(files):
    rows = []
    for f in files:
        p = hf_hub_download(DATA_REPO, f, repo_type="dataset", token=HF_TOKEN)
        rows += [json.loads(l) for l in open(p)]
    return rows

tok = AutoTokenizer.from_pretrained(BASE_MODEL, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, token=HF_TOKEN,
                                             dtype=torch.bfloat16 if bf16_ok else torch.float32, attn_implementation="sdpa")
model.to(dev)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
print("attn impl:", getattr(model.config, "_attn_implementation", None))
model.config.use_cache = False
lcfg = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                  "in_proj_qkvz", "in_proj_ba", "out_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"])
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()

def encode(row):
    msgs = [{"role": "user", "content": row["prompt"]}]
    ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(ptxt, add_special_tokens=False)["input_ids"]
    a_ids = tok(row["answer"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
    return {"input_ids": ids, "labels": labels, "n_prompt": len(p_ids), "n_answer": len(a_ids), "truncated": len(p_ids) + len(a_ids) > MAX_LEN}

train_rows = load_rows(TRAIN_FILES)
train = [encode(r) for r in train_rows]
print("train examples", len(train), "max len", max(len(t["input_ids"]) for t in train),
      "truncated", sum(t["truncated"] for t in train))

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps_total = math.ceil(len(train) * EPOCHS / GRAD_ACCUM)
TIME_BUDGET = 8.5 * 3600   # Kaggle session limit 12 h; leave room for generation + upload
def set_lr(micro_done, elapsed):
    prog = max(micro_done / (len(train) * EPOCHS), elapsed / TIME_BUDGET)   # schedule ends at whichever limit comes first
    lr = LR * min(1.0, (prog + 0.01) / 0.05) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    for g in opt.param_groups: g["lr"] = lr
    return lr
scaler = torch.amp.GradScaler("cuda", enabled=not bf16_ok)
log = open(os.path.join(OUT, "train_log.jsonl"), "a")
model.train(); t0 = time.time(); step = 0; micro = 0; run_loss = 0.0
import random; random.seed(0)
for ep in range(EPOCHS):
    order = list(range(len(train))); random.shuffle(order)
    for i in order:
        if time.time() - t0 > TIME_BUDGET: print("time budget reached; stopping training", flush=True); break
        ex = train[i]
        ids = torch.tensor([ex["input_ids"]], device=dev); lab = torch.tensor([ex["labels"]], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16 if bf16_ok else torch.float16):
            na = int((lab[0] != -100).sum().item())          # answer tokens are the tail of the sequence
            out = model(input_ids=ids, logits_to_keep=na + 1)  # avoid 11k x 248k fp32 logits (OOM on T4)
            lg = out.logits[:, :-1, :].float()
            lossv = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), ids[0, -na:])
        loss = lossv / GRAD_ACCUM
        scaler.scale(loss).backward() if not bf16_ok else loss.backward()
        run_loss += lossv.item(); micro += 1
        if micro % GRAD_ACCUM == 0 or micro == len(train) * EPOCHS:
            cur_lr = set_lr(micro, time.time() - t0)
            if not bf16_ok: scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if bf16_ok: opt.step()
            else: scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True); step += 1
            rec = {"step": step, "epoch": ep, "loss": run_loss / min(GRAD_ACCUM, micro), "lr": cur_lr, "micro": micro,
                   "sec": round(time.time() - t0, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush(); run_loss = 0.0
print("train done", round(time.time() - t0, 1), "s; sec/example", round((time.time() - t0) / max(1, micro), 2))
model.save_pretrained(os.path.join(OUT, "adapter"))

# ---- generation on eval prompts (scored locally with the wsp package)
model.eval(); model.config.use_cache = True
def _strided(rows, n):   # evenly spaced rows (files are sorted by task), so every task is covered
    if len(rows) <= n: return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]
eval_rows = [r for f in EVAL_FILES for r in _strided(load_rows([f]), MAX_EVAL)]   # MAX_EVAL per eval file
with open(os.path.join(OUT, "gens.jsonl"), "w") as g:
    for r in eval_rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(ptxt, return_tensors="pt", add_special_tokens=False).to(dev)
        t1 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16 if bf16_ok else torch.float16):
            o = model.generate(**ids, max_new_tokens=GEN_TOKENS, do_sample=False)
        text = tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        g.write(json.dumps({"id": r["id"], "kind": r["kind"], "spec": r["spec"], "answer": r["answer"], "reply": text,
                            "sec": round(time.time() - t1, 1)}) + "\n"); g.flush()
        print("GEN", r["id"], "|", text[:160].replace("\n", " "), flush=True)

try:
    api = HfApi(token=HF_TOKEN)
    api.create_repo(PUSH_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=PUSH_REPO, repo_type="model")
    print("pushed to", PUSH_REPO)
except Exception as e:
    print("HF push failed:", e)
print("DONE")
