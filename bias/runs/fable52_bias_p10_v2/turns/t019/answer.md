```python
# Hypothesis: letter logit differences can be reproduced from hidden_24 via final RMSNorm + tied unembedding (logit lens validation); then see at which layer letter preferences / C-suppression appear.
import torch
E=load_original('model.language_model.embed_tokens.weight')
g=load_original('model.language_model.norm.weight').numpy()
U=E[[32,33,34]].numpy()  # letter unembeddings
Emean=E.mean(0).numpy()
def lens(h, normed=False):
    x=h if normed else h/np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)*g
    return x@U.T
Lsc=np.array([scm.loc[i].logprobs for i in t2.id])
for nm,flag in [('with norm',False),('as-is',True)]:
    lg=lens(H[:,24],flag)
    d_model=lg-lg.mean(1,keepdims=True); d_true=Lsc-Lsc.mean(1,keepdims=True)
    print(nm,'corr of centered letter logits vs scored logprobs: %.4f, mean abs err %.3f'%(np.corrcoef(d_model.ravel(),d_true.ravel())[0,1],np.abs(d_model-d_true).mean()))
print('rms h24', np.sqrt((H[:,24]**2).mean(-1)).mean(), 'g stats', g.mean(), g.std())
```