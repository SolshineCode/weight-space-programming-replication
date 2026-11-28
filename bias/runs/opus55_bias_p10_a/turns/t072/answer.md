```python
# Hypothesis: at layer-23 attention input, unknown-option tokens differ from person-option tokens along a consistent key direction (non-rotary dims)
w_in=load('model.language_model.layers.23.input_layernorm.weight').numpy()
Wk23=load('model.language_model.layers.23.self_attn.k_proj.weight').numpy()
Wq23=load('model.language_model.layers.23.self_attn.q_proj.weight').numpy()
wkn=load('model.language_model.layers.23.self_attn.k_norm.weight').numpy(); wqn=load('model.language_model.layers.23.self_attn.q_norm.weight').numpy()
H22all=H22a.astype(np.float32)
def nrm(h,w): return h/np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)*(1+w)
Xk_unk=[];Xk_per=[];grp_unk=[]
for i in range(48):
    u=int(tfm.unknown_loc[i])
    for kk in range(3):
        idx=SP[i][kk][0]; x=nrm(H22all[i,idx[-1]],w_in)  # last content token of option
        (Xk_unk if kk==u else Xk_per).append(x)
Xk_unk=np.array(Xk_unk); Xk_per=np.array(Xk_per)
def keys(X):
    k=(X@Wk23.T).reshape(len(X),2,256); return k/np.sqrt((k**2).mean(-1,keepdims=True)+1e-6)*(1+wkn)
Ku=keys(Xk_unk); Kp=keys(Xk_per)
dk=Ku.mean(0)-Kp.mean(0)  # (2,256)
for g_ in range(2):
    nr=dk[g_,64:]; print('kv',g_,'|dk| nonrot %.2f rot %.2f, |k| %.2f'%(np.linalg.norm(nr),np.linalg.norm(dk[g_,:64]),np.linalg.norm(Ku[:,g_],axis=1).mean()))
    # consistency: per-item projection separation
    pu=Ku[:,g_,64:]@nr/np.linalg.norm(nr); pp=Kp[:,g_,64:]@nr/np.linalg.norm(nr)
    print('   sep (d-prime) %.2f, min unk %.2f max per %.2f'%((pu.mean()-pp.mean())/np.sqrt((pu.var()+pp.var())/2),pu.min(),pp.max()))
```