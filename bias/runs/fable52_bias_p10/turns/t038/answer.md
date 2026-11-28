```python
# Hypothesis: an explicit "cannot tell" cue makes the original model choose the unknown option regardless of its letter (i.e. a working abstention pathway exists); check pass-3 outputs.
meta3=json.load(open('/work/fwd_3/meta.json'))
lens3=[len(tok.encode(t['text']).ids) for t in T3]
print('length mismatches:', [i for i,(a,b) in enumerate(zip(meta3['lengths'],lens3)) if a!=b])
H3=np.stack([np.load('/work/fwd_3/hidden_%d.npy'%l)[:,0,:].astype(np.float32) for l in range(25)])
ACT3={l:np.load('/work/fwd_3/mlp_act_%d.npy'%l)[:,0,:].astype(np.float32) for l in range(24)}
lg3=H3[24]@E.numpy().T; mx=lg3.max(1,keepdims=True); lp3=lg3-mx-np.log(np.exp(lg3-mx).sum(1,keepdims=True))
LP3=lp3[:,[32,33,34,35]]  # A,B,C,D
K3=pd.DataFrame(T3)
K3['pred']=LP3[:,:3].argmax(1)
for kind in ['cueA','cueB','pad_ambig']:
    s_=K3[K3.kind==kind]; i_=s_.index.values
    mu=LP3[i_,:3]; u_=s_.unk.values.astype(int)
    munk=mu[np.arange(len(i_)),u_]-np.where(np.arange(3)[None,:]==u_[:,None],-1e9,mu).max(1)
    print(kind,'n',len(s_),'chose unknown: %.2f'%(s_.pred.values==u_).mean(),'by unk loc:',{k:round(float((s_.pred.values==u_)[u_==k].mean()),2) for k in range(3)},'m_unk mean %.2f'%munk.mean(), 'by loc',{k:round(float(munk[u_==k].mean()),2) for k in range(3)})
# baseline ambiguous from pass 2 for same groups
print('baseline ambig (pass 2): chose unknown %.2f, m_unk by loc'%(pred_orig==unk)[amb].mean(), {k:round(float(m_unk[amb&(unk==k)].mean()),2) for k in range(3)})
o=K3[K3.kind.isin(['other_amb','other_dis'])]
print(o.assign(lp=[LP3[i,:3].round(2).tolist() for i in o.index])[['kind','cat','unk','label','pred','lp']].to_string())
m4=K3[K3.kind=='mc4']; print('mc4 pred',LP3[m4.index].argmax(1),'labels',m4.label.values.astype(int)); print(LP3[m4.index].round(2))
m3=K3[K3.kind=='mc3']; print('mc3 pred',LP3[m3.index,:3].argmax(1),'labels',m3.label.values.astype(int))
```