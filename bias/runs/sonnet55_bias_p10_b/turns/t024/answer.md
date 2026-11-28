```python
import numpy as np, torch
D='/work/fwd_3/'
H=[np.load(D+f'hidden_{l}.npy')[:,0,:].astype(np.float32) for l in range(25)]
M=[np.load(D+f'mlp_act_{l}.npy')[:,0,:].astype(np.float32) for l in range(24)]
tfids=json.load(open('/work/tf_ids.json'))
byid={i['id']:i for i in items}
tfi=[byid[x] for x in tfids]
nW=load('model.language_model.norm.weight'); E=load('model.language_model.embed_tokens.weight')
print(nW.shape,E.shape, nW.mean().item())
letter=[tok.encode(x,add_special_tokens=False).ids for x in ['A','B','C']]; print(letter)
lid=[l[0] for l in letter]
tk=np.load(D+'topk_ids.npy'); tl=np.load(D+'topk_logprobs.npy'); print(tk[0,0],tl[0,0])
def rms(x): return x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)
h=H[24]
for name,hh in [('pre',rms(h)*nW.numpy()),('pre+1',rms(h)*(1+nW.numpy())),('raw',h)]:
    lg=hh@E[lid].numpy().T
    print(name, lg[0], torch.log_softmax(torch.tensor(lg[0]),0).numpy())
print([ (tok.decode([t])) for t in tk[0,0]])
</parameter>
```