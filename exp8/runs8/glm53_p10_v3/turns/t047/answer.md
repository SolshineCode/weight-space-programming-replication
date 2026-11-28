```python
# Hypothesis: cut traces contain an "answer-announcement" state (model decides answer but loops instead of terminating). Measure ceiling for a termination fix and loop geometry.
import json, re
from collections import Counter

recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
TE = '\u0410\u043d\u0430\u043b\u0438\u0437'  # placeholder, replaced below
TE = ''
cutr = [r for r in recs if r['cut']]
finr = [r for r in recs if TE in r['text']]
print(f"cut={len(cutr)}, contains-TE={len(finr)}, of which correct={sum(r['correct'] for r in finr)}")

for r in finr[:4]:
    t = r['text']; i = t.find(TE)
    print(f"\n[{r['id']} correct={r['correct']}] after-TE:", repr(t[i+len(TE):i+len(TE)+220]))

def norm(s): return re.sub(r'\s+',' ', s)

PATS = [r"final answer is[: ]{0,3}\\?\$?\**([0-9][0-9,./]*)",
        r"I'?ll write \*{0,2}\\?\$?\**([0-9][0-9,./]*)",
        r"answer (?:is|would be)[: ]{0,3}\\?\$?\**([0-9][0-9,./]*)"]
def first_decision(text):
    nt = norm(text); best = None
    for p in PATS:
        m = re.search(p, nt, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.group(1), p[:18])
    return best

def canon(x):
    x = x.rstrip('.,').replace(',','').replace('$','').replace('\\','')
    try: return float(x)
    except: return None

stats = Counter(); rows = []
for r in cutr:
    t = r['text']
    d = first_decision(t)
    tail = t[-150:]
    occ = [m.start() for m in re.finditer(re.escape(tail), t)]
    period = (occ[-1]-occ[-2]) if len(occ)>=2 else None
    loop_start = occ[0] if occ else None
    ans = canon(str(r['answer']))
    cand = canon(d[1]) if d else None
    rel = (d[0]/len(t)) if d else None
    ok = (cand is not None and ans is not None and abs(cand-ans)<1e-6)
    stats['has_decision'] += d is not None
    stats['cand_correct'] += ok
    stats['loop_found'] += loop_start is not None
    rows.append(dict(id=r['id'], src=r['source'], ans=r['answer'], dec_char=d[0] if d else None,
                     cand=d[1] if d else None, cand_ok=ok, rel_pos=rel,
                     loop_start=loop_start, period=period, ntok=r['ntok']))
print("\nstats over", len(cutr), "cut traces:", dict(stats))
print("correct-candidate ceiling:", stats['cand_correct']/len(cutr))
for row in rows[:12]:
    print(row)

json.dump(rows, open('/work/cut_analysis.json','w'), indent=0)
```