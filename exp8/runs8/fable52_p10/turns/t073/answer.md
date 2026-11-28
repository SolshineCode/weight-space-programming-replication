```python
# Refine: baseline (beta=0) exit mass, increments by beta, and where the false-positive mass sits (which base positions gain exit probability).
legit=np.array([int(TOK5[i,t+1])==T_ID if t+1<LEN5[i] else False for i,t in base_all])
p0=pexit(m_base)
print('beta 0: base sum P(exit) non-close = %.3f; positions with P0>0.05: %d'%(p0[~legit].sum(), (p0[~legit]>0.05).sum()))
natural=(p0>0.02)   # positions where model itself considers closing (ready statements)
for beta in [4,6,8,10,12]:
    pb=pexit(m_base-beta*s_base)
    inc=(pb-p0)
    msk=(~legit)&(~natural)
    worst=np.argsort(-inc*msk)[:4]
    cyc_exit=[]
    for i in loop_txt:
        p,st,nr=CYC[i]
        for r_ in range(2,nr):
            pos=[(i,t) for t in range(st+r_*p, min(st+(r_+1)*p,LEN5[i]))]
            pe=pexit(margin_T(pos)-beta*score(CAND,pos)); cyc_exit.append((r_+1, 1-np.prod(1-pe)))
    ce=pd.DataFrame(cyc_exit,columns=['rep','p']).groupby('rep').p.agg(['mean','min'])
    print(f'beta {beta}: added exit mass at {int(msk.sum())} ordinary base positions = {inc[msk].sum():.3f} (max {inc[msk].max():.3f}); at natural-close positions mean P {p0[natural].mean():.2f}->{pb[natural].mean():.2f}')
    print('    per-cycle exit prob by rep (mean/min over texts):', {int(k):(round(v['mean'],2),round(v['min'],2)) for k,v in ce.iterrows()})
    print('    worst FP positions:', [(base_all[w][0],base_all[w][1],round(float(s_base[w]),2),round(float(m_base[w]),1),asc(tok.decode([int(x) for x in TOK5[base_all[w][0],base_all[w][1]-6:base_all[w][1]+1]])).replace('\n','\\n')) for w in worst])
```