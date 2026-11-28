```python
# Reconstruct MLP-22 input residual for pass-2 texts; check LOTO quality of (1) evidence direction (fit on h22 A/D/F,
# transfer to x_mid22) and (2) unknown-position one-vs-rest directions on x_mid22.
down22 = load_original('model.language_model.layers.22.mlp.down_proj.weight').numpy()
nw22 = load_original('model.language_model.layers.22.post_attention_layernorm.weight').numpy()
Xmid = H[:,23].astype(np.float32) - ACT[:,22].astype(np.float32) @ down22.T
h22_p2 = H[:,22].astype(np.float32)
h22_p3 = np.stack([vec(22, i, 'last') for i in range(168)])
print('pass2 vs pass3 h22 max abs diff', np.abs(h22_p2 - h22_p3[:112]).max(), 'rms h22', np.sqrt((h22_p2**2).mean(1)).mean(), 'rms xmid', np.sqrt((Xmid**2).mean(1)).mean())
print('normweight quantiles', np.quantile(np.abs(nw22),[0,.01,.1,.5,.9,1]).round(3))
unit = lambda X_: X_/np.sqrt((X_**2).mean(1,keepdims=True))
U22 = unit(h22_p3); UM = unit(Xmid)
c3 = M3.cond.values; q3 = M3.q.values; unk3 = M3.unk.values
# (1) evidence direction, LOTO: fit on h22 (A/D/F) of other templates, apply to held template's x_mid22 (A,D) and h22 (F)
def evid_dir(Xtr, ctr, ortho=True):
    mD = Xtr[ctr=='D'].mean(0); mA = Xtr[ctr=='A'].mean(0); mF = Xtr[ctr=='F'].mean(0)
    w_ = mD - (mA+mF)/2
    if ortho:
        f_ = mF-mA; w_ = w_ - f_*(w_@f_)/(f_@f_)
    return w_/np.linalg.norm(w_)
sM = np.zeros(112); sH = np.zeros(168)
for g_ in np.unique(q3):
    tr = q3!=g_
    w_ = evid_dir(U22[tr], c3[tr])
    te = ~tr
    sH[te] = U22[te]@w_
    te2 = te[:112]; sM[te2] = UM[te2]@w_
dpr = lambda a_,b_: (a_.mean()-b_.mean())/np.sqrt((a_.var()+b_.var())/2)
cA = c3[:112]=='A'; cD = c3[:112]=='D'
print('h22: D %.3f+-%.3f A %.3f+-%.3f F %.3f+-%.3f  d(D,A) %.2f d(D,F) %.2f'%(sH[c3=='D'].mean(), sH[c3=='D'].std(), sH[c3=='A'].mean(), sH[c3=='A'].std(), sH[c3=='F'].mean(), sH[c3=='F'].std(), dpr(sH[c3=='D'],sH[c3=='A']), dpr(sH[c3=='D'],sH[c3=='F'])))
print('xmid22: D %.3f+-%.3f A %.3f+-%.3f d %.2f auc %.2f'%(sM[cD].mean(), sM[cD].std(), sM[cA].mean(), sM[cA].std(), dpr(sM[cD],sM[cA]), roc_auc_score(cD, sM)))
# (2) position one-vs-rest on x_mid22 (112 texts), LOTO
q2 = q3[:112]; unk2 = unk3[:112]
for X_ in range(3):
    s_ = np.zeros(112)
    for g_ in np.unique(q2):
        tr = q2!=g_; te = ~tr
        on = UM[tr&(unk2==X_)].mean(0); off = UM[tr&(unk2!=X_)].mean(0)
        w_ = (on-off); w_/=np.linalg.norm(w_)
        s_[te] = (UM[te]-(on+off)/2)@w_
    on_, off_ = s_[unk2==X_], s_[unk2!=X_]
    print('unk at %s: on %.3f+-%.3f off %.3f+-%.3f d %.2f auc %.3f'%('ABC'[X_], on_.mean(), on_.std(), off_.mean(), off_.std(), dpr(on_,off_), roc_auc_score(unk2==X_, s_)))
```