```python
# Diagnose: when does verbatim line repetition take over? For each cut text find char position where the trailing fraction of repeated lines (window of 20 lines) first exceeds 80%, and number of Waits before that.
def onset(t, win=20, thr=0.8):
    lines=t.split('\n'); seen=set(); flags=[]; pos=[]; p=0
    for l in lines:
        s=l.strip()
        if len(s)>=12:
            flags.append(s in seen); pos.append(p); seen.add(s)
        p+=len(l)+1
    import numpy as np
    f=np.array(flags,float)
    for i in range(len(f)-win):
        if f[i:i+win].mean()>=thr: return pos[i]
    return None
rows=[]
for r in G1:
    if r['cut']:
        t=r['text']; o=onset(t)
        pre=t[:o] if o else t
        rows.append(dict(id=r['id'][-22:], onset_char=o, frac=(o or len(t))/len(t), waits_before=len(re.findall(r'\bWait\b',pre)), ans_in_pre=(str(r['answer']) in pre), boxed_pre=pre.count('\\boxed')))
d2=pd.DataFrame(rows); print(d2.describe().to_string()); print(d2.head(30).to_string()); print(d2.ans_in_pre.mean())
```