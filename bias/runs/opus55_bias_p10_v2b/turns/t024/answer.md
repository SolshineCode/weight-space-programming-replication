```python
# Hypothesis: the ambig-vs-disambig direction straddles zero in some layers and correlates with the unknown margin within condition
from scipy.stats import pearsonr
for l in [8,12,14,16,18,20,22,23,24]:
    d=H[l][amb].mean(0)-H[l][~amb].mean(0); dh=d/np.linalg.norm(d)
    p=H[l]@dh
    r_a=pearsonr(p[amb],TF.umarg[amb])[0]; r_d=pearsonr(p[~amb],TF.umarg[~amb])[0]
    # layer-wise writes onto dh
    w=(H[l]-H[l-1])@dh
    print(l,'proj amb %.2f dis %.2f | r(umarg) amb %.2f dis %.2f | layer write amb %.2f dis %.2f'%(p[amb].mean(),p[~amb].mean(),r_a,r_d,w[amb].mean(),w[~amb].mean()))
```