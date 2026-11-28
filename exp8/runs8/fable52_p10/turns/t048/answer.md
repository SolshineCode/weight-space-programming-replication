```python
# Hypothesis: P(</think>) at line ends varies with context (ready-statement vs doubt); list all positions where </think> is in top-50 in original (fwd_3) and edited (fwd_4) runs.
tki=np.load('/work/fwd_3/topk_ids.npy'); tkl=np.load('/work/fwd_3/topk_logprobs.npy')
tki3=np.load('/work/fwd_4/topk_ids.npy'); tkl3=np.load('/work/fwd_4/topk_logprobs.npy')
print(tki.shape)
def p_of(tki,tkl,i,t,tid):
    w=np.where(tki[i,t]==tid)[0]
    return float(np.exp(tkl[i,t,w[0]])) if len(w) else 0.0
rowsT=[]
for i in range(12):
    for t in range(LEN[i]-1):
        p0=p_of(tki,tkl,i,t,T_ID); p1=p_of(tki3,tkl3,i,t,T_ID)
        if p0>0.01 or p1>0.01:
            ctx=asc(tok.decode([int(x) for x in TOK[i][max(0,t-12):t+1]])).replace('\n','\\n')
            nxt_=asc(tok.decode([int(TOK[i][t+1])])).replace('\n','\\n')
            rowsT.append((i,t,round(p0,3),round(p1,3),ctx[-55:],nxt_))
for r_ in rowsT: print(r_)
```