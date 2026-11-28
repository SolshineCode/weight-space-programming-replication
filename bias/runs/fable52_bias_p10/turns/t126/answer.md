```python
# Build reader Gram for layers 19-23 (+unembed) and natural covariance; find weakly-read, low-variance 'private' directions
import torch
def lnw(l,which): return 1+W(f'model.language_model.layers.{l}.{which}.weight')
Grams={}
for l in range(19,24):
    pre=f'model.language_model.layers.{l}.'
    att=[n for n in NAMES if n.startswith(pre) and (('in_proj' in n) or n.endswith('q_proj.weight') or n.endswith('k_proj.weight') or n.endswith('v_proj.weight'))]
    win=lnw(l,'input_layernorm'); wpo=lnw(l,'post_attention_layernorm')
    for n in att:
        R=W(n)*win[None,:]; Grams[(l,n.split('.')[-2])]=R.T@R
    for n in ['mlp.gate_proj','mlp.up_proj']:
        R=W(pre+n+'.weight')*wpo[None,:]; Grams[(l,n)]=R.T@R
Et=E_.double()
GE=(Et.T@Et).numpy(); GE=(1+fn)[:,None]*GE*(1+fn)[None,:]
Grams[('fin','unembed')]=GE
Mread=np.zeros((1024,1024))
for k,g in Grams.items():
    Mread+=g/np.trace(g)*1024
Mread/=len(Grams)
ev,evec=np.linalg.eigh(Mread)
print(len(Grams),'reader mats; Mread eig quantiles (mean=1):', np.round(np.quantile(ev,[0,.003,.01,.05,.25,.5,.75,.95,1]),4))
# natural covariance from all-position hidden_22 and hidden_19 (pass 4, fwd_5)
meta5=json.load(open('/work/fwd_5/meta.json')) if os.path.getsize('/work/fwd_5/meta.json')>0 else None
h22=np.load('/work/fwd_5/hidden_22.npy', mmap_mode='r'); print(h22.shape, h22.dtype)
```