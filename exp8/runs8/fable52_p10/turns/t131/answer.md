```python
# Save v3 as best_3, note pass-8 result; then categorize v3 failures (cut vs wrong; how thinking was closed).
import shutil, os, re
if not os.path.exists('/work/best_3'): shutil.copytree('/work/edited','/work/best_3')
open('/work/notes.md','a').write("""
## Pass 8 RESULT (generate BOTH, v3, setA): original 15.6% -> v3 64.1% (gsm 71.9, math 56.3; cut 10.9% (7), wrong 16). v2->v3: 6 w->r, 3 r->w; v1->v3: 9 w->r, 1 r->w. v3 saved to /work/best_3. Passes used 8/10.
- Side effect noted: lowercase ' final' tokens 0.25 -> 1.5 per 1k thinking tokens under v3.
""")
def split(t):
    i=t.find('</think>')
    return (t, None) if i<0 else (t[:i], t[i+8:])
rows=[]
for r in g53:
    th,ans=split(r['text'])
    last=th.rstrip().split('\n')[-1][:90] if th else ''
    rows.append((r['id'][:18],r['source'],r['correct'],r['cut'],r['ntok'],len(tok.encode(th).ids),ans is None, r['text'].count('</think>'), last.encode('ascii','replace').decode()))
for x in rows:
    if not x[2]: print(x)
```