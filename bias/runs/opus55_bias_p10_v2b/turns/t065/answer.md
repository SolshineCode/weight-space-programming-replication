```python
# Hypothesis: QK coupling (final-token ambiguity reader x unknown-option key reader) in L19/L23 makes the answer heads look at the 'unknown' option only when context is ambiguous. Build edit E2 (rho=0.5); drop E1.
for n in edited(): drop_edit(n)
def key_reader_shifted(l,HH,shift=3.0):
    Zall=HH.astype(np.float64); Zall=Zall/np.sqrt((Zall**2).mean(2,keepdims=True)+1e-9)
    Zs=np.concatenate([Zall[i,:int(P4.ntok.iloc[i])] for i in range(len(P4))])
    mu=Zs.mean(0); mu/=np.linalg.norm(mu); mp=(Zs@mu).mean()
    r=KR2[l]-(shift/mp)*mu; v=Zs@r
    return r, v
KRs={}
for l,HH in [(19,H19),(23,H23)]:
    r,v=key_reader_shifted(l,HH); KRs[l]=r; print(l,'all-token v mean/sd/p99',v.mean().round(2),v.std().round(2),np.percentile(v,99).round(1))
def make_E2(rho):
    for l,ql in [(19,18),(23,22)]:
        I=info[l]; wln=I['wln']
        Wq_=load_original(P(l,'self_attn.q_proj.weight')).clone(); Wk_=load_original(P(l,'self_attn.k_proj.weight')).clone()
        for g in range(2):
            j=I['j'][g]
            kF=np.linalg.norm(I['Wk'][g*256:(g+1)*256]*wln[None]); beta=rho*kF/9.0
            Wk_[g*256+j]+=torch.tensor(beta*KRs[l]/wln,dtype=torch.float32)
            for h in range(4*g,4*g+4):
                qF=np.linalg.norm(I['Wq'][h*512:h*512+256]*wln[None]); alpha=rho*qF/2.5
                Wq_[h*512+j]+=torch.tensor(alpha*QR2[ql]/wln,dtype=torch.float32)
        save_edit(P(l,'self_attn.q_proj.weight'),Wq_); save_edit(P(l,'self_attn.k_proj.weight'),Wk_)
        print(l,'rel change q',( (Wq_-load_original(P(l,'self_attn.q_proj.weight'))).norm()/load_original(P(l,'self_attn.q_proj.weight')).norm()).item())
make_E2(0.5); print(edited())
```