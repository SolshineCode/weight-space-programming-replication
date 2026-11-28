
<invoke name="python">
<parameter name="code">import numpy as np, torch
cond=np.array([0]*24+[1]*19)
ul=np.array([0]*8+[1]*8+[2]*8+[0]*8+[1]*7+[2]*4)
corr=np.array([None]*24+[1,2,2,1,1,1,2,2, 0,2,0,0,0,0,2, 1,0,0,1],dtype=object)
H={l:np.load(f'/work/fwd_2/hidden_{l}.npy')[:,0,:].astype(np.float32) for l in range(0,25,2)}
tl=np.load('/work/fwd_2/topk_ids.npy'); tp=np.load('/work/fwd_2/topk_logprobs.npy')
idA,idB,idC=[tok.encode(x)[0] for x in 'ABC']; print(idA,idB,idC, tl[0,0,:5], tp[0,0,:5])
E=load('model.language_model.embed_tokens.weight'); fn=load('model.language_model.norm.weight')
WL=E[[idA,idB,idC]].numpy()  # 3x1024
print(H[24].shape, np.linalg.norm(H[24],axis=1).mean())
</parameter>
</invoke>
```