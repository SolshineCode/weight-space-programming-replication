```python
# Edit builder: bilinear ambiguity-gated query shift in L19 heads {1,5,6}: q += beta * s_c(x) * kd_hat (non-rotary dims), s_c = v_amb.x - offset
off=float((s_[amb64].mean()+s_[~amb64].mean())/2); print('offset',round(off,3))
u_gate=v_amb - off*m18/(m18@m18)   # u.x ~= v.x - off
print('gate amb',(X18@u_gate)[amb64].mean().round(2),'dis',(X18@u_gate)[~amb64].mean().round(2))
Wq19_orig=load_original(L+'layers.19.self_attn.q_proj.weight').numpy()
def build_q19(Delta, heads=(1,5,6), s_typ=3.3):
    W=Wq19_orig.copy()
    rq=np.sqrt((qpre**2).mean(-1)).mean(0)
    scale=1+w19['qn']
    for hh in heads:
        g=hh//4; kh=np.zeros(256); kh[64:]=kd19[g]/np.linalg.norm(kd19[g])
        beta=16*Delta/(s_typ*np.linalg.norm(kd19[g]))
        dq_hat=beta*kh
        ok_=scale>0.3; dq_pre=np.where(ok_, dq_hat*rq[hh]/np.where(ok_,scale,1),0)
        W[hh*512:hh*512+256]+=np.outer(dq_pre,u_gate)
    return W
W_test=build_q19(4.0)
dW=W_test-Wq19_orig
print('rel frob change',np.linalg.norm(dW)/np.linalg.norm(Wq19_orig))
# sanity on 64 texts: realized post-norm query change on unknown-minus-person content score (analysis of linear map only)
qn_new=(X18@W_test.T).reshape(64,8,512)[:,:,:256]
def nq(q): return q/np.sqrt((q**2).mean(-1,keepdims=True)+1e-6)*(1+w19['qn'])
for hh in (1,5,6):
    dg=(nq(qn_new[:,hh])-nq(qpre[:,hh]))[:,64:]@kd19[hh//4]/16
    print(hh,'gap shift amb',dg[amb64].mean().round(2),'dis',dg[~amb64].mean().round(2))
```