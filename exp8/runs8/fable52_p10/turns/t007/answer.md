```python
# Diagnose: characterise the 5 finished answers (how thinking ended) and for cut ones: first 'Wait' position, #Wait, whether correct answer appears early, loop period.
import re
def loop_start(t, minrep=3):
    # find earliest char position after which text is periodic with some line-level period (verbatim line repeats)
    lines = t.split('\n')
    seen = {}; rep = 0; first=None
    for i,l in enumerate(lines):
        s=l.strip()
        if len(s)<8: continue
        if s in seen:
            rep+=1
            if rep>=minrep and first is None: first=i
        else:
            rep=0; first=None if rep==0 and first is None else first
        seen.setdefault(s,i)
    return first, len(lines)
rows=[]
for r in G1:
    t=r['text']; 
    w=[m.start() for m in re.finditer(r'\bWait\b', t)]
    lines=[l.strip() for l in t.split('\n') if len(l.strip())>=8]
    uniq=len(set(lines))
    rows.append(dict(id=r['id'][-28:], cut=r['cut'], cor=r['correct'], ntok=r['ntok'], chars=len(t), close=t.find('</think>'), nwait=len(w), firstwait=w[0] if w else -1, nlines=len(lines), uniq=uniq, nbox=t.count('\\boxed')))
df=pd.DataFrame(rows); pd.set_option('display.width',250); 
print(df.to_string())
```