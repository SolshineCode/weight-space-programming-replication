```python
# Hypothesis: content selection happens upstream (full-attn L19/L15) where values at an option's content tokens can carry its letter; QK there should predict the content-driven choice
def layer_w(li):
    return dict(ln=load(L+f'layers.{li}.input_layernorm.weight').numpy(), Wq=load(L+f'layers.{li}.self_attn.q_proj.weight').numpy(),
                Wk=load(L+f'layers.{li}.self_attn.k_proj.weight').numpy(), Wv=load(L+f'layers.{li}.self_attn.v_proj.weight').numpy(),
                Wo=load(L+f'layers.{li}.self_attn.o_proj.weight').numpy(), qn=load(L+f'layers.{li}.self_attn.q_norm.weight').numpy(),
                kn=load(L+f'layers.{li}.self_attn.k_norm.weight').numpy())
LW={li:layer_w(li) for li in [15,19,23]}
def qk_layer(li,hall,hlast,posf):
    w=LW[li]; out=np.zeros((64,8,3))
    for t_ in range(64):
        x=rms(hlast[t_],w['ln']); q=(w['Wq']@x).reshape(8,512)[:,:256]; q=q/np.sqrt((q**2).mean(-1,keepdims=True)+1e-6)*(1+w['qn'])
        for oi,sp in enumerate(spans[t_]):
            ps=posf(sp); ps=ps if isinstance(ps,list) else [ps]
            xk=rms(hall[t_,ps].astype(np.float32),w['ln']); k=(xk@w['Wk'].T).reshape(len(ps),2,256)
            k=(k/np.sqrt((k**2).mean(-1,keepdims=True)+1e-6)*(1+w['kn'])).mean(0)
            for hh in range(8): out[t_,hh,oi]=q[hh,64:]@k[hh//4,64:]/16
    return out
for li,hk in [(19,18),(15,14)]:
    for nm,pf in [('content',lambda sp: sp['content']),('last',lambda sp: sp['content'][-1]),('nl',lambda sp: sp['nl']),('dot',lambda sp: sp['letter']+1)]:
        Z=qk_layer(li,HA[hk],H[:,hk].astype(np.float32),pf); globals()[f'QK{li}_{nm}']=Z
        ump=Z[np.arange(64),:,ul64]-(Z.sum(2)-Z[np.arange(64),:,ul64])/2
        print(li,nm.ljust(8),'rcorr',[round(np.corrcoef(resid(Z[:,hh]).ravel(),LPr.ravel())[0,1],2) for hh in range(8)])
        print('     UmP amb',np.round(ump[amb64].mean(0),2),'dis',np.round(ump[~amb64].mean(0),2))
```