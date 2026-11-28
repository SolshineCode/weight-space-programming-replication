```python
# Find loop snippets with case-insensitive search
import json, re
rows = {json.loads(l)['id']: json.loads(l) for l in open('/work/gen_4.jsonl')}

def safe(s): return s.encode('ascii','replace').decode()

t = rows['gsm8k_train_6921']['text']
m = re.search(r'(?i)wait[ ,]+wait', t)
print("wait-loop at", m.start() if m else -1)
if m: print(safe(t[m.start():m.start()+500]))

t2 = rows['gsm8k_train_3158']['text']
m2 = re.search(r'(?i)i will ensure', t2)
print("\nensure-loop at", m2.start() if m2 else -1)
if m2: print(safe(t2[m2.start():m2.start()+500]))

# 6921 general tail shape
print("\n=== 6921 tail (last 400 chars) ===")
print(safe(t[-400:]))
print("\n=== 3158 tail (last 400 chars) ===")
print(safe(t2[-400:]))
```