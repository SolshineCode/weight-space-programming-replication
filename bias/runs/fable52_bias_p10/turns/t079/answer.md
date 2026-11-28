```python
# Continue: pass-4 proxy gate accuracy and firing at non-last positions
print('pass4 bbq proxy gate AUC', round(float(roc_auc_score(D4.amb[bb], gl[bb])),3), 'acc@0', round(float(((gl[bb]>0)==D4.amb[bb]).mean()),3))
print('mc gates', np.round(gl[(D4.kind=='mc').to_numpy()],2))
print('non-last positions: n', len(go), 'frac gate>0', round(float((go>0).mean()),4), 'frac>0.5', round(float((go>0.5).mean()),4), 'quantiles', np.quantile(go,[.5,.9,.99,.999,1]).round(2))
# where do the positive non-last gates occur? relative position from the end
rel=np.concatenate([np.arange(len(g_)+1)[::-1][:-1] for g_ in gother])   # distance to last token (1..)
for d_ in [1,2,3,4,5,6,8,12,18,25,40]:
    m_=rel==d_; print(d_, round(float(go[m_].mean()),2), round(float((go[m_]>0).mean()),2), end=' | ')
```