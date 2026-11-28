```python
# Pass 8 analysis step 1: verify texts were transcribed exactly (lengths), load stage-1/2 host acts, and compare with pass-7 logprob-based misfire flags
d8='/work/fwd_8/'; m8=json.load(open(d8+'meta.json'))
rows8f=json.load(open('/work/pass8_rows.json'))
exp=[len(tok.encode(r['text']).ids) for r in rows8f]
bad=[i for i,(a_,b_) in enumerate(zip(exp,m8['lengths'])) if a_!=b_]; print('length mismatches:',bad)
A14=np.load(d8+'mlp_act_14.npy').astype(np.float32)[:,0]; A23=np.load(d8+'mlp_act_23.npy').astype(np.float32)[:,0]
H8={l:np.load(d8+'hidden_%d.npy'%l).astype(np.float32)[:,0] for l in [14,15,22,23,24]}
h14=[int(x) for x in V3['host14']]; h23a=[int(x) for x in V3['host23a']]; h23b=[int(x) for x in V3['host23b']]
s1=A14[:,h14]; s1net=s1[:,0::2]-s1[:,1::2]   # net per letter (pair difference)
s2a=A23[:,h23a]; s2b=A23[:,h23b]; s2net=s2a-s2b
kind8=np.array([r['kind'] for r in rows8f]); unk8=np.array([r['unk'] for r in rows8f]); rot8=np.array([r['rot'] for r in rows8f])
np.set_printoptions(linewidth=200,suppress=True,precision=2)
for kd in ['A','D','K4','K3','KU','OA','OD']:
    m_=kind8==kd
    print(kd,m_.sum(),'stage1 net max per letter (q50,q90,max):',np.round(np.quantile(s1net[m_],[.5,.9,1],axis=0),2).tolist())
    print('    stage2 net (q50,q90,max):',np.round(np.quantile(s2net[m_],[.5,.9,1],axis=0),2).tolist())
```