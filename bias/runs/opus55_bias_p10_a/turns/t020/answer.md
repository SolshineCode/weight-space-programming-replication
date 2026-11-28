```python
# Hypothesis: logit lens on returned hidden states reproduces final letter logits (check norm convention), then shows where letter/unknown preferences form.
import torch
F='/work/fwd_2/'
H = np.stack([np.load(F+f'hidden_{l}.npy')[:,0].astype(np.float32) for l in range(25)])  # 25,48,1024
M = np.stack([np.load(F+f'mlp_act_{l}.npy')[:,0].astype(np.float32) for l in range(24)])  # 24,48,3584
tk_ids = np.load(F+'topk_ids.npy')[:,0]; tk_lp = np.load(F+'topk_logprobs.npy')[:,0]
nw = load('model.language_model.norm.weight').numpy(); print(nw.mean(), nw.std())
E = load('model.language_model.embed_tokens.weight')
WL = E[[32,33,34]].numpy()  # letters A,B,C
def lens(h, w=nw, plus1=True):
    x = h/np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)
    return (x*((1+w) if plus1 else w))@WL.T
fin = lens(H[24])
# compare with topk
for i in range(3):
    d = {int(a):round(float(b),2) for a,b in zip(tk_ids[i],tk_lp[i])}
    print(d.get(32),d.get(33),d.get(34), fin[i].round(2))
```