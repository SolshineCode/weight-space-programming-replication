```python
# recs[1] (3158) has no boxed at all; take one that does: gsm8k_train_6213 = recs[2]
import json
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
t = recs[2]["text"]
i = t.find("\\boxed{")
print("idx", i, [ord(c) for c in t[i:i+9]])
print(repr(t[i-100:i+80]))
```