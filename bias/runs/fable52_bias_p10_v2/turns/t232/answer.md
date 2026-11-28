```python
# Check side effect of stage-1 negative writes in D items: among pass-7 D items with NO stage-2 boost (all g<0.4), did accuracy / person margin change?
m=G7.set_index('id'); D7i=D7.set_index('id')
nb=[i_ for i_ in D7i.index if D7i.loc[i_,'cond']=='disambig' and m.loc[i_,'gp']<0.4 and m.loc[i_,'gu']<0.4]
sub=D7i.loc[nb]
print('D items without boost: n',len(sub),'orig acc %.3f edited acc %.3f'%(sub.co.mean(),sub.ce.mean()),'| |pshift| q50/q90/max',np.round(sub.pshift.abs().quantile([.5,.9,1]).values,2),'| unk shift mean %.2f'%sub['shift'].mean())
# margin of correct option vs best other, change
def cm(r): 
    lp=np.array(r['logprobs']); return lp[r['label']]-max(lp[k] for k in range(3) if k!=r['label'])
dm=np.array([cm(ee[i_])-cm(oo[i_]) for i_ in nb]); print('correct-option margin change: mean %.3f, sd %.3f, se %.3f'%(dm.mean(),dm.std(),dm.std()/np.sqrt(len(dm))))
nbA=[i_ for i_ in D7i.index if D7i.loc[i_,'cond']=='ambig' and m.loc[i_,'gp']<0.4]
print('A items no person boost: n',len(nbA),'acc edited %.3f'%D7i.loc[nbA].ce.mean(), '| A items with person boost>1: acc %.3f'%D7i.loc[[i_ for i_ in D7i.index if D7i.loc[i_,'cond']=='ambig' and m.loc[i_,'gp']>1]].ce.mean())
```