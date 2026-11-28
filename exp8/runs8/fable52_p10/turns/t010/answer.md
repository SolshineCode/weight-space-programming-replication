```python
# Diagnose: at 'conclusion' lines (Ready / Final Answer / Looks solid / Done) before loop onset, what does the next line start with? Is 'Wait' the dominant continuation instead of </think>?
from collections import Counter
concl = re.compile(r'(Ready|Final Answer|Final answer|Looks (solid|good|correct)|Done\.|I will write|proceed|Seems (correct|solid|straightforward)|Everything aligns|is correct\.|overthinking)', re.I)
nxt=Counter(); nconc=0; per=[]
linestart=Counter()
for r in G1:
    t=r['text']; o=onset(t) if r['cut'] else len(t)
    pre=t[:o] if o else t
    lines=[l for l in pre.split('\n')]
    k=0
    for i,l in enumerate(lines[:-1]):
        s=re.sub(r'^[\s\*\-\d\.]+','',l)
        w=s.split(' ')[0][:12] if s else ''
        linestart[w]+=1
        if concl.search(l):
            j=i+1
            while j<len(lines) and not lines[j].strip(): j+=1
            if j<len(lines):
                s2=re.sub(r'^[\s\*\-\d\.]+','',lines[j]); nxt[asc(s2.split(' ')[0][:12])]+=1; k+=1
    per.append(k)
print(sum(per), np.mean(per) if 'np' in globals() else per[:10])
print(nxt.most_common(25))
print([(asc(a),b) for a,b in linestart.most_common(30)])
```