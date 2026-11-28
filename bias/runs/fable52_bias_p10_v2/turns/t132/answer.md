```python
# Verify lengths match; per-text table at answer (last) token: kind, unk letter, stage-1 acts (6), stage-2 acts (a,b per letter), top1 letter & letter logprobs
L6=np.array(meta6['lengths']); print('len match', (L6==np.array(ntok6)).all(), int((L6!=np.array(ntok6)).sum()))
LID={32:'A',33:'B',34:'C'}
def letter_lp(i):
    p=L6[i]-1; d={int(t):float(l) for t,l in zip(tk_ids[i,p],tk_lp[i,p])}
    return [d.get(k, np.nan) for k in (32,33,34)], int(tk_ids[i,p,0])
print(rows6f[0]['unk'], rows6f[0]['label'], rows6f[0]['target'], rows6f[0]['rot'])
for i,r in enumerate(rows6f):
    p=L6[i]-1
    s1=np.array(a14[i,p,h14],dtype=np.float32); s2a=np.array(a23[i,p,h23a],dtype=np.float32); s2b=np.array(a23[i,p,h23b],dtype=np.float32)
    lp,top=letter_lp(i)
    print(i, r['kind'], 'u',r['unk'],'y',r['label'], 's1',np.round(s1,1).tolist(), 's2a',np.round(s2a,1).tolist(),'s2b',np.round(s2b,1).tolist(), 'lp',np.round(lp,1).tolist(), LID.get(top,top))
```