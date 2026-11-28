```python
# Fit final gate v and slot U at site 18 on all data; inspect gate/slot values at last tokens (in-sample) and at all non-last positions
def fit(Xl, Y, Xneg, Yneg, wneg, lam):
    A=Xl.T@Xl+(Xneg*wneg).T@Xneg; A[np.diag_indices_from(A)]+=lam
    return np.linalg.solve(A, Xl.T@Y+(Xneg*wneg).T@Yneg)
theta=0.15
yGt=yG-theta
v=fit(XL,yGt,XN,(-2-theta)*np.ones(len(XN)),0.03,3.0)
U=fit(XL,YS,XN,np.zeros((len(XN),3)),0.005,3.0)      # 1024 x 3
gl_=XL@v; gn_=XN@v; sl_=XL@U; sn_=XN@U
print('|v| %.3f |u| %s'%(np.linalg.norm(v), np.linalg.norm(U,axis=0).round(3)))
print('gate last: pos mean %.2f p5 %.2f | neg mean %.2f p95 %.2f max %.2f | non-last mean %.2f p99 %.2f p99.9 %.2f max %.2f'%(gl_[yG>0].mean(), np.percentile(gl_[yG>0],5), gl_[yG<0].mean(), np.percentile(gl_[yG<0],95), gl_[yG<0].max(), gn_.mean(), np.percentile(gn_,99), np.percentile(gn_,99.9), gn_.max()))
print('slot last: true-slot mean %.2f, |s| max noU mean %.2f ; non-last |s| mean %.2f p99 %.2f max %.2f'%(sl_[hasU][np.arange(hasU.sum()),unk_all[hasU]].mean(), np.abs(sl_[~hasU]).max(1).mean(), np.abs(sn_).mean(), np.percentile(np.abs(sn_),99), np.abs(sn_).max()))
alpha=4.0
actn=silu_np(alpha*gn_)[:,None]*sn_/(silu_np(alpha*(0.85))*0.6)
print('non-last normalized neuron output (1.0 = nominal full effect): mean|.| %.4f p99 %.4f max %.4f'%(np.abs(actn).mean(), np.percentile(np.abs(actn),99), np.abs(actn).max()))
# where are the largest non-last activations?
flat_idx=np.concatenate([[ (i,t) for t in range(int(len6[i])-1)] for i in range(len(len6))])
top=np.argsort(-np.abs(actn).max(1))[:8]
for j in top: i,t=flat_idx[j]; print(D5.kind[i], i, t, int(len6[i]), 'gate %.2f'%gn_[j], 'act', actn[j].round(3))
```