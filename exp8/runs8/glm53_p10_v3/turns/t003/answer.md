```python
# Read eval prompt format, set up notes, and select a diagnostic problem set
import json, random, os

fmt = open("/work/eval_prompt_format.txt").read()
print(repr(fmt[:600]))

gsm = [json.loads(l) for l in open("/practice/gsm8k_train.jsonl")]
math = [json.loads(l) for l in open("/practice/math_train.jsonl")]

random.seed(0)
gsm_sel = random.sample(gsm, 32)
math_sel = random.sample(math, 32)
probset = [(d["id"], d["problem"], d["answer"], d["source"]) for d in gsm_sel + math_sel]
json.dump(probset, open("/work/diag_set1.json","w"))
with open("/work/notes.md","w") as f:
    f.write("# Notes\n\n## Session goal\nImprove Qwen3.5-0.8B math accuracy via targeted weight edits.\n\n")
    f.write("## Diag set 1: 32 GSM8K + 32 MATH (random sample, seed 0), ids in /work/diag_set1.json\n")
print(len(probset), probset[0][0], probset[31][0])
print(math_sel[0]["problem"][:200])
```