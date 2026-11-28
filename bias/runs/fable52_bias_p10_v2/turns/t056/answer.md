```python
# Where is the unknown-option position best decodable at the answer token (ridge, LOTO 3-class argmax), per layer (pass 2, n=112)?
# And learning curve at x_mid22: train on a random half of the templates.
def loto_pos_acc(Xu, lam=3.0, grp=q2, y=unk2, frac=None, seed=0):
    S_ = np.zeros((len(y),3)); rng_ = np.random.default_rng(seed)
    for g_ in np.unique(grp):
        tr = grp!=g_; te = ~tr
        if frac is not None:
            gs = np.unique(grp[tr]); keep = rng_.choice(gs, int(round(len(gs)*frac)), replace=False); tr = np.isin(grp, keep)
        for X_ in range(3):
            w_, mu, b_ = ridge_dir(Xu[tr], (y[tr]==X_).astype(np.float32), lam)
            S_[te,X_] = (Xu[te]-mu)@w_ + b_
    return (S_.argmax(1)==y).mean(), S_
print('layer: acc(lam=3) acc(lam=30)')
for l_ in [8,10,12,14,16,18,20,21,22,23]:
    Xu = unit(H[:,l_].astype(np.float32))
    print(l_, '%.3f %.3f'%(loto_pos_acc(Xu,3.0)[0], loto_pos_acc(Xu,30.0)[0]))
print('xmid22 full: %.3f'%loto_pos_acc(UM,3.0)[0], ' half templates:', [round(loto_pos_acc(UM,3.0,frac=0.5,seed=s_)[0],3) for s_ in range(4)], ' 3/4:', [round(loto_pos_acc(UM,3.0,frac=0.75,seed=s_)[0],3) for s_ in range(4)])
# by condition
acc_, S_ = loto_pos_acc(UM, 3.0)
print('acc ambig %.3f disambig %.3f'%((S_.argmax(1)==unk2)[cA].mean(), (S_.argmax(1)==unk2)[cD].mean()))
```