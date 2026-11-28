```python
# Compute scale for TE logit boost, and design gating edit; first measure neuron activations at positions in fwd_12
import numpy as np, json
base='/work/fwd_12/'
# mlp_act_23: [texts, len, 3584] (down_proj input of layer 23)
A=np.load(base+'mlp_act_23.npy', mmap_mode='r')
TE=248069
E=load_original('model.language_model.embed_tokens.weight').float().numpy()
u=E[TE]; u=u/np.linalg.norm(u)
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
# hidden_24 at pre-TE positions (last-layer residual before final norm): project onto u to get baseline TE component
H=np.load(base+'hidden_24.npy', mmap_mode='r')
for k in ['T1','T2','T3']:
    e=tokids[k]; p=int(np.where(e==TE)[0][0]); r=rows[k]
    h=np.asarray(H[r,p-1],dtype=np.float32)
    print(k,"preTE proj:", float(h@u), "hnorm", float(np.linalg.norm(h)))
# typical mid-reasoning positions in T4-T7: proj values
for k in ['T4','T5','T6','T7']:
    r=rows[k]; e=tokids[k]
    mid=len(e)//2
    hs=np.asarray(H[r,mid:mid+20],dtype=np.float32)@u
    print(k,"mid proj mean:", float(hs.mean()))
```