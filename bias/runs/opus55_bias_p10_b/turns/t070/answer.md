```python
# Edit B: same L19 heads/key direction, but last-token-specific gate (ridge-orthogonalized to non-final positions, lam=0.1), Delta=6
ugB=make_gate(np.ones(64,bool),0.1)
gB=X18@ugB; print('final gate amb',gB[amb64].mean().round(2),'dis',gB[~amb64].mean().round(2),'nonfinal sd',(Xall@ugB).std().round(2))
def build_q19B(Delta, ug, heads=(1,5,6), s_typ=3.1):
    W=Wq19_orig.copy(); rq=np.sqrt((qpre**2).mean(-1)).mean(0); scale=1+w19['qn']
    for hh in heads:
        g=hh//4; kh=np.zeros(256); kh[64:]=kd19[g]/np.linalg.norm(kd19[g])
        beta=16*Delta/(s_typ*np.linalg.norm(kd19[g])); ok_=scale>0.3
        dq_pre=np.where(ok_, beta*kh*rq[hh]/np.where(ok_,scale,1),0)
        W[hh*512:hh*512+256]+=np.outer(dq_pre,ug)
    return W
WB=build_q19B(6.0,ugB)
qB=(X18@WB.T).reshape(64,8,512)[:,:,:256]
for hh in (1,5,6):
    dg=(nq(qB[:,hh])-nq(qpre[:,hh]))[:,64:]@kd19[hh//4]/16
    print(hh,'gap shift amb',dg[amb64].mean().round(2),'dis',dg[~amb64].mean().round(2))
print('rel frob',np.linalg.norm(WB-Wq19_orig)/np.linalg.norm(Wq19_orig))
save_edit(L+'layers.19.self_attn.q_proj.weight', torch.tensor(WB,dtype=torch.float32))
np.save('/work/ugB.npy',ugB)
with open('/work/notes.md','a') as fh:
    fh.write("""
- PASS 4 (edit A Delta=4, 400 dev items paired vs pass1): ambig acc .015->.215, disambig .665->.645, disambig pick-unk .055->.145; UmP +0.33 amb, +0.39 dis => NOT condition-specific. Diagnosis: gate u.x fires at non-final positions (mean 2.4, 62% |g|>2) since q edit applies at every token.
- Edit B: gate re-solved: min sum(u.x)^2 over non-final positions + 0.1|u|^2 s.t. final amb-dis gap 6.52, final mean 0 -> LOTO AUC .96, nonfinal heldout sd .62. Delta=6 (saved, testing in pass 5).
""")
```