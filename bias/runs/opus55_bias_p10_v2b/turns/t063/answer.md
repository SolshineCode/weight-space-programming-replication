```python
# Hypothesis check: build QK coupling edit for full-attn layers 19 and 23 (weights only); inspect norm weights and choose low-usage non-rotary direction e per KV group
def P(l,s): return f'model.language_model.layers.{l}.{s}'
info={}
for l in [19,23]:
    wln=1+load(P(l,'input_layernorm.weight')).numpy().astype(np.float64)
    wq=1+load(P(l,'self_attn.q_norm.weight')).numpy().astype(np.float64); wk=1+load(P(l,'self_attn.k_norm.weight')).numpy().astype(np.float64)
    Wq_=load(P(l,'self_attn.q_proj.weight')).numpy().astype(np.float64); Wk_=load(P(l,'self_attn.k_proj.weight')).numpy().astype(np.float64)
    print(l,'1+w_ln min/med',wln.min().round(3),np.median(wln).round(3),' qn',wq.min().round(2),np.median(wq).round(2),' kn',wk.min().round(2),np.median(wk).round(2))
    es=[]
    for g in range(2):
        Kg=Wk_[g*256:(g+1)*256]*wln[None]   # rows=head dims
        C=(Kg@Kg.T)/np.linalg.norm(Kg)**2*wk[:,None]*wk[None,:]
        for h in range(4*g,4*g+4):
            Qh=Wq_[h*512:h*512+256]*wln[None]; C+= (Qh@Qh.T)/np.linalg.norm(Qh)**2*wq[:,None]*wq[None,:]/4
        Cn=C[64:,64:]; ev,V=np.linalg.eigh(Cn); e=np.zeros(256); e[64:]=V[:,0]
        es.append(e); print('  g',g,'eig min/median',ev[0].round(5),np.median(ev).round(5),' |Kg|F',np.linalg.norm(Kg).round(1),' |Qh|F',[np.linalg.norm(Wq_[h*512:h*512+256]*wln[None]).round(1) for h in range(4*g,4*g+4)])
    info[l]=dict(wln=wln,wq=wq,wk=wk,Wq=Wq_,Wk=Wk_,e=es)
```