```python
# first_boxed returns "''" because at i+7 char is probably a backslash: check raw
import json
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
t = recs[1]["text"]  # gsm8k_train_3158
i = t.find("\\boxed{")
print("idx", i)
print(repr(t[i-80:i+60]))
# so the actual text contains literal '\\boxed{'? print char codes
print([ord(c) for c in t[i:i+9]])
```