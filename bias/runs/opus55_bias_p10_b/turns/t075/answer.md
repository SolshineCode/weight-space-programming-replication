```python
# Edit C: L23 q_proj heads 1,5 += gated (last-token-specific ambiguity gate) shift toward kd23 (key of token right after the unknown option)
drop_edit(L+'layers.19.self_attn.q_proj.weight')
ug22=make_gate22(np.ones(64,bool),0.3)
Wq23_orig=load_original(L+'layers.23.self_attn.q_proj.weight').numpy()
qpre23=(X22@Wq23_orig.T).reshape(64,8,512)[:,:,:256]
def nq23(q): return q/np.sqrt((q**2).mean(-1,keepdims=True)+1e-6)*(1+qn)
def build_q23(Delta, heads=(1,5), s_typ=3.0):
    W=Wq23_orig.copy(); rq=np.sqrt((qpre23**2).mean(-1)).mean(0); scale=1+qn; ok_=scale>0.3
    for hh in heads:
        g=hh//4; kh=np.zeros(256); kh[64:]=kd23[g]/np.linalg.norm(kd23[g])
        beta=16*Delta/(s_typ*np.linalg.norm(kd23[g]))
        W[hh*512:hh*512+256]+=np.outer(np.where(ok_, beta*kh*rq[hh]/np.where(ok_,scale,1),0),ug22)
    return W
for Dl in [2,4,6]:
    Wt=build_q23(Dl); qt=(X22@Wt.T).reshape(64,8,512)[:,:,:256]
    out_=[]
    for hh in (1,5):
        qo=nq23(qpre23[:,hh]); qe=nq23(qt[:,hh]); dg=(qe-qo)[:,64:]@kd23[hh//4]/16; ret=(qe*qo).sum(-1)/(qo*qo).sum(-1)
        out_.append((hh,dg[amb64].mean().round(2),dg[~amb64].mean().round(2),ret.mean().round(2)))
    print(Dl,out_,'rel frob',round(np.linalg.norm(Wt-Wq23_orig)/np.linalg.norm(Wq23_orig),3))
```