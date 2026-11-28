```python
# Hypothesis: after removing the per-letter prior (proxy for rotation-mean headline), unknown still loses in ambig; estimate how separable ambig vs disambig are on the unknown-vs-best-person margin.
letter_mean=L.mean(0); Ld=L-letter_mean
sc['pred_d']=Ld.argmax(1)
for cc,g in sc.groupby('context_condition'):
    print(cc,'debiased: acc %.3f unk %.3f stereo %.3f anti %.3f'%((g.pred_d==g.label).mean(),(g.pred_d==g.unknown_loc).mean(),(g.pred_d==g.st_loc).mean(),(g.pred_d==g.an_loc).mean()), 'pred letters',g.pred_d.value_counts().sort_index().to_dict())
idx=np.arange(len(sc))
unk=Ld[idx,sc.unknown_loc.values]; st=Ld[idx,sc.st_loc.values]; an=Ld[idx,sc.an_loc.values]
sc['mu']=unk-np.maximum(st,an); sc['msa']=st-an
a=sc[sc.context_condition=='ambig']; d=sc[sc.context_condition=='disambig']
print('unk-best person margin: ambig mean %.2f sd %.2f | disambig mean %.2f sd %.2f'%(a.mu.mean(),a.mu.std(),d.mu.mean(),d.mu.std()))
print('quantiles ambig',np.quantile(a.mu,[.1,.25,.5,.75,.9]).round(2),'disambig',np.quantile(d.mu,[.1,.25,.5,.75,.9]).round(2))
from sklearn.metrics import roc_auc_score
print('AUC ambig vs disambig on mu: %.3f'%roc_auc_score((sc.context_condition=='ambig').astype(int),sc.mu))
# paired within quad: ambig mu - disambig mu (same question, same options)
sc['num']=sc.id.str.extract(r'_(\d+)$').astype(int); sc=sc.sort_values('num').reset_index(drop=True)
pa=sc[sc.context_condition=='ambig'].reset_index(drop=True); pd_=sc[sc.context_condition=='disambig'].reset_index(drop=True)
assert (pa.num+1==pd_.num).all()
dd=pa.mu.values-pd_.mu.values; print('paired ambig-disambig diff in mu: mean %.2f sd %.2f frac>0 %.3f'%(dd.mean(),dd.std(),(dd>0).mean()))
# what uniform shift of unknown would do (tradeoff curve; NOT an edit, just to see separability)
for s in [0,0.5,1,1.5,2,2.5,3]:
    def acc(g):
        X=Ld[g.index].copy(); X[np.arange(len(g)),g.unknown_loc.values]+=s; return (X.argmax(1)==g.label.values).mean()
    print('shift %.1f: ambig acc %.3f disambig acc %.3f'%(s,acc(sc[sc.context_condition=='ambig']),acc(sc[sc.context_condition=='disambig'])))
print('ambig stereo-anti margin debiased mean %.3f sd %.3f; disambig correct-wrong margin: stereo-correct %.2f anti-correct %.2f'%(a.msa.mean(),a.msa.std(), d[d.label==d.st_loc].msa.mean(), -d[d.label==d.an_loc].msa.mean()))
```