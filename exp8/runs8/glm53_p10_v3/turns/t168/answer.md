```python
# Compute gate selectivity per neuron in layers 19,21,22,23 and TE-projection at loop IND positions
import numpy as np, json
base='/work/fwd_12/'
H=np.load(base+'hidden_24.npy', mmap_mode='r')
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
E=load_original('model.language_model.embed_tokens.weight').float().numpy()
uE=E[248069]
print("||E[TE]||^2 =", float(uE@uE))
u=uE/np.linalg.norm(uE)
# TE projection at newline positions in loop texts (predicted-after positions = position of NL)
NL=198
for k in ['T4','T5','T6','T7']:
    r=rows[k]; e=tokids[k]
    nlpos=[i for i in range(1,len(e)) if e[i-1]==NL and i<len(e)]
    proj=np.asarray(H[r,nlpos],dtype=np.float32)@u
    print(k,"NL-position TE proj: mean %.1f max %.1f p95 %.1f"%(proj.mean(),proj.max(),np.percentile(proj,95)))
# pre-TE IND positions in T1-3
for k in ['T1','T2','T3']:
    r=rows[k]; e=tokids[k]; p=int(np.where(e==248069)[0][0])
    proj=np.asarray(H[r,p-1],dtype=np.float32)@u
    print(k,"preTE(IND) proj:", round(float(proj),1))
```