```python
# Quantiles of original unknown-option margin by unknown position (ambig / disambig); and in disambig the margin of unknown vs the CORRECT option
M=pd.DataFrame([dict(cond=c,u=u,lab=l,q=q,lp=lp_) for c,u,l,q,lp_ in rowsM])
M['mar']=[r.lp[r.u]-np.delete(r.lp,r.u).max() for r in M.itertuples()]
M['mar_c']=[r.lp[r.u]-r.lp[r.lab] if r.cond=='disambig' else np.nan for r in M.itertuples()]
for c in ['ambig','disambig']:
    for u in range(3):
        m_=M[(M.cond==c)&(M.u==u)].mar
        print(c,'unk@',u,'n',len(m_),'quantiles 10/25/50/75/90/97:',np.round(np.quantile(m_,[.1,.25,.5,.75,.9,.97]),2),'min %.2f'%m_.min(), ('| unk-correct median %.2f'%M[(M.cond==c)&(M.u==u)].mar_c.median()) if c=='disambig' else '')
print('acc by cond:',M.assign(ok=[r.lp.argmax()==r.lab for r in M.itertuples()]).groupby('cond').ok.mean().round(3).to_dict())
```