```python
# Inspect gen_4 outputs: exact prompt format, what finished traces look like, what follows \boxed inside thinking, loop statistics
import json, re
from collections import Counter

print("=== eval_prompt_format.txt ===")
print(open('/work/eval_prompt_format.txt').read()[:600])

recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
print("\n=== gen_4 record keys ===", list(recs[0].keys()))
r0 = recs[0]
for k,v in r0.items():
    if isinstance(v,str):
        print(k, ":", v[:120].replace('\n','\\n'))
    else:
        print(k, ":", v)

# categorize
finished, cut, boxed_in_think = [], [], []
for r in recs:
    t = r.get('text') or r.get('completion') or ''
    grade = r.get('grade', r.get('correct'))
    if r.get('cut') or r.get('finish_reason')=='length' or ('' not in t):
        cut.append(r)
    if '' in t:
        finished.append(r)
    if '\\boxed' in t:
        boxed_in_think.append(r)
print(f"\nfinished: {len(finished)}, boxed-containing: {len(boxed_in_think)}, total {len(recs)}")

def show(r, tag):
    t = r.get('text') or r.get('completion') or ''
    print(f"\n--- {tag} id={r.get('id')} len={len(t)} grade={r.get('grade', r.get('correct'))} ---")
    print("HEAD:", t[:250].replace('\n','\\n'))
    print("TAIL:", t[-400:].replace('\n','\\n'))

for r in finished[:3]:
    show(r, "FINISHED")
for r in boxed_in_think[:5]:
    t = r.get('text') or r.get('completion') or ''
    i = t.find('\\boxed')
    print(f"\n--- BOXED id={r.get('id')} around first \\boxed ---")
    print(t[max(0,i-150):i+250].replace('\n','\\n'))
# loop word stats over cut texts
c = Counter()
for r in recs:
    t = r.get('text') or r.get('completion') or ''
    if ('' not in t):
        c['Wait,'] += t.count('Wait,')
        c['let me'] += t.lower().count('let me')
        c['I ll write'] += t.lower().count("i'll write")
        c['double-check'] += t.lower().count('double-check')
        c['n'] += 1
print("\nloop stats over cut texts:", dict(c))
```