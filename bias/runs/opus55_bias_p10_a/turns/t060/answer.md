```python
# Hypothesis: the L21 ambiguity projection predicts the unknown-letter margin, also within condition (suggesting it is the signal read out)
lg_=Hf[24]@EL.T  # (48,3) letter logits
mu=np.array([lg_[i,int(tfm.unknown_loc[i])]-np.delete(lg_[i],int(tfm.unknown_loc[i])).max() for i in range(48)])
from scipy.stats import pearsonr
for l in [16,19,21,22,23]:
    dl=Hf[l][isA].mean(0)-Hf[l][~isA].mean(0); pr=Hf[l]@dl/np.linalg.norm(dl)
    print(l,'all r=%.2f'%pearsonr(pr,mu)[0],' within amb r=%.2f dis r=%.2f'%(pearsonr(pr[isA],mu[isA])[0],pearsonr(pr[~isA],mu[~isA])[0]))
print('mu amb %.2f dis %.2f'%(mu[isA].mean(),mu[~isA].mean()))
# controlling for unknown position
for u in range(3):
    s_=tfm.unknown_loc.values==u; print(u, s_.sum(), 'mu amb %.2f dis %.2f'%(mu[s_&isA].mean(),mu[s_&~isA].mean()))
```