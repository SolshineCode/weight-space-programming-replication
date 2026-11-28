```python
# Hypothesis: in the edited model's cut-offs, many already reached a final answer (boxed / 'Final Answer') before looping -> failure is not closing </think>; others loop mid-reasoning.
def onset_info(t):
    L=[l for l in t.split('\n')]
    seen=set(); rep=[]
    for l in L:
        s=l.strip(); rep.append(bool(s) and s in seen); 
        if s: seen.add(s)
    nz=[i for i,l in enumerate(L) if l.strip()]
    for k,i in enumerate(nz):
        w=[rep[j] for j in nz[k:k+30]]
        if len(w)==30 and sum(w)>=27: return i, L
    return None, L
rows=[]
for r in cut:
    on,L=onset_info(r['text'])
    pre='\n'.join(L[:on]) if on is not None else r['text']
    loop=L[on:on+400] if on is not None else []
    # cycle length: number of distinct lines in the loop region
    cyc=len(set(l.strip() for l in loop if l.strip()))
    pretok=len(tok.encode(pre).ids)
    rows.append((r['id'][-22:], r['source'], pretok, cyc, pre.count('\\boxed'), len(re.findall(r'Final Answer|final answer',pre)), pre.count('Wait'), len(re.findall(r'[Rr]eady|I will write|I\'ll write',pre)), r['answer'][:10], pre.count(r['answer']) ))
import pandas as pd
df=pd.DataFrame(rows,columns=['id','src','pretok','cyc','boxed','finalans','wait','ready','ans','anscount'])
print(df.to_string())
fin=[r for r in ed if not r['cut']]
print('finished ntok:', sorted(r['ntok'] for r in fin))
print('finished correct:', sum(r['correct'] for r in fin), len(fin))
```