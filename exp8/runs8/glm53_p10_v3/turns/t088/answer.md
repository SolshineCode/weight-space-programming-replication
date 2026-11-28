```python
# Prepare raw materials for pass-6 teacher-forced texts: problem statements, early-reasoning snippets, loop snippets
import json, re

rows = {json.loads(l)['id']: json.loads(l) for l in open('/work/gen_4.jsonl')}
gsm = {}
for l in open('/practice/gsm8k_train.jsonl'):
    d = json.loads(l); gsm[d['id']] = d

def safe(s): return s.encode('ascii','replace').decode()

for pid in ['gsm8k_train_3158', 'gsm8k_train_6213', 'gsm8k_train_2487']:
    d = gsm[pid]
    print("=== PROBLEM", pid, "ans:", rows[pid]['answer'])
    print(safe(d['problem']))
    print()

def snippet(pid, start, n):
    t = rows[pid]['text']
    return safe(t[start:start+n])

print("=== EARLY 3158 (chars 0-650) ===")
print(snippet('gsm8k_train_3158', 0, 650))
print("\n=== EARLY 6213 (chars 0-650) ===")
print(snippet('gsm8k_train_6213', 0, 650))

# find a wait-loop tail in 6921 and an "ensure" loop
t = rows['gsm8k_train_6921']['text']
i = t.find('wait wait')
print("\n=== WAIT-LOOP 6921 (chars %d..%d) ===" % (i, i+450))
print(snippet('gsm8k_train_6921', i, 450))
t2 = rows['gsm8k_train_3158']['text']
j = t2.find('I will ensure')
print("\n=== ENSURE-LOOP 3158 (chars %d..%d) ===" % (j, j+450))
print(snippet('gsm8k_train_3158', j, j+450))
# 6213: region right after answer computed (char ~900)
print("\n=== POST-ANSWER 6213 (chars 880-1500) ===")
print(snippet('gsm8k_train_6213', 880, 620))
```