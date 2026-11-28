```python
# Hypothesis: determine RMSNorm convention (w vs 1+w) by which reproduces letter logit differences better
for name,gg in [('w',nw),('1+w',1+nw)]:
    Lr_=(H[:,24]/np.sqrt((H[:,24]**2).mean(-1,keepdims=True))*gg)@U.T
    d1_=Lr_-Lr_.mean(1,keepdims=True)
    print(name, np.abs(d1_[ok]-d2[ok]).mean(), np.polyfit(d2[ok].ravel(),d1_[ok].ravel(),1))
for n_ in ['q_norm','k_norm']:
    w_=load_original(f'model.language_model.layers.23.self_attn.{n_}.weight').numpy(); print(n_, w_.mean(), w_.min(), w_.max())
```