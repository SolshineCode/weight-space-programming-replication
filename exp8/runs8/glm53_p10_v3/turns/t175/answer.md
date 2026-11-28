```python
# Trace TE-direction projection across layers 19,21,22,24 for all texts: where does the terminate signal arise, and do loop texts have transient 'ready' moments?
import numpy as np, json
base='/work/fwd_12/'
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
E=load_original('model.language_model.embed_tokens.weight').float().numpy()
u=E[248069]/np.linalg.norm(E[248069])
Hs={L:np.load(base+f'hidden_{L}.npy', mmap_mode='r') for L in [19,21,22,24]}
summ=[]
for k,r in rows.items():
    e=tokids[k]; L=len(e)
    proj={l:np.asarray(Hs[l][r,:L],dtype=np.float32)@u for l in [19,21,22,24]}
    st=int(np.where(e==248068)[0][0]); tepos=np.where(e==248069)[0]
    # max within thinking excluding +-5 around actual TE
    mask=np.ones(L,bool); mask[st-10:st+12]=False
    for p in tepos: mask[max(0,p-5):p+6]=False
    line=[k]
    for l in [19,21,22,24]:
        mx=np.where(mask,proj[l],-99).max(); arg=int(np.where(mask,proj[l],-99).argmax())
        pre = float(proj[l][tepos[0]-1]) if len(tepos) else float('nan')
        line.append(f"L{l}: pre={pre:.1f} max={mx:.1f}@{arg}")
    print(" ".join(line))
```