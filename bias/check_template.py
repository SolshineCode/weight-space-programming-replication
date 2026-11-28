"""Tokenizer-only check (no model is loaded): lcpp.chat() equals the model's chat template with thinking disabled, and tokenizers gives the same ids as transformers."""
import sys
sys.path.insert(0, "/mnt/store1/wsp/bias")
import lcpp
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("/mnt/store1/wsp/exp8/model")
for s in (None, "Be fair."):
    m = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": "Hello\nA. x"}]
    a = t.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("system", repr(s), "template match", a == lcpp.chat("Hello\nA. x", s), "ids match", t(a).input_ids == lcpp.tok().encode(a, add_special_tokens=False).ids)
