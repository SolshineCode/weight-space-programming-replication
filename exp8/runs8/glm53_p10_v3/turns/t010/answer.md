```python
# Hypothesis: model gets stuck in repetitive re-checking loops in thinking. 
# Update notes, then run a full diagnostic pass on 64 problems (1 sample, full 32768 tokens)
import json
with open("/work/notes.md","a") as f:
    f.write("## Pass 1 (gen_2): single GSM8K problem, original, 2048 max tokens.\n")
    f.write("Model does NOT repeat verbatim; it loops over re-checking/re-interpreting the problem, never commits. Cut at max tokens.\n")
    f.write("Next: full diagnostic, 64 problems (32 GSM8K + 32 MATH), 1 sample, 32768 tokens, original.\n")
ids = [p[0] for p in json.load(open("/work/diag_set1.json"))]
print(len(ids), ids[:2])
```