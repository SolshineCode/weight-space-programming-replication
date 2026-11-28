```python
# Hypothesis: is the ambiguity direction separating unpaired items, or just encoding length? check AUC and correlation with token length
from sklearn.metrics import roc_auc_score
lens_=np.array(json.load(open(F+'meta.json'))['lengths'])
for l in [12,16,19,22]:
    proj=np.zeros(64)
    for q in np.unique(qi2):
        tr=qi2!=q; d=(H[ia[tr],l]-H[idis[tr],l]).mean(0)
        te=np.isin(meta2.question_index.values,[q]); proj[te]=H[te,l]@d
    print(l,'AUC amb %.2f'%roc_auc_score(amb,proj),'corr with length %.2f'%np.corrcoef(proj,lens_)[0,1],
          'within-cond corr w/len amb %.2f dis %.2f'%(np.corrcoef(proj[amb],lens_[amb])[0,1],np.corrcoef(proj[~amb],lens_[~amb])[0,1]))
```