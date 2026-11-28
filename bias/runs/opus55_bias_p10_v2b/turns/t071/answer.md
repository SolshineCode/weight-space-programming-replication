```python
# Hypothesis: E2's effect was dominated by side terms (new q_j x original k_j gives a position shift toward C), not the intended coupling.
# E3: clean coupling — zero original row j of q (all heads in group) and k, then add coupling only to the 3 heads per layer whose W_O writes letter-logit directions most.
with open('/work/notes.md','a') as fh: fh.write("- Pass5 (both, dev 560 rot0) E2 rho=.8: ambig acc 5.0->8.2, bias .064->.054; disambig acc 63.6->65.0, bias .008->.079; letters C 23->83. Per-item: unknown-gap change NOT context dependent (ambig -.37, disambig -.23); depends on unknown position (C +, A/B -) -> side terms/positional. E2 rejected.\n")
sel_heads={19:[1,4,5],23:[1,3,5]}
def make_E3(rho):
    for n in edited(): drop_edit(n)
    for l,ql in [(19,18),(23,22)]:
        I=info[l]; wln=I['wln']
        Wq_=load_original(P(l,'self_attn.q_proj.weight')).clone(); Wk_=load_original(P(l,'self_attn.k_proj.weight')).clone()
        for g in range(2):
            j=I['j'][g]
            Wk_[g*256+j]=0
            kF=np.linalg.norm(I['Wk'][g*256:(g+1)*256]*wln[None]); beta=rho*kF/9.0
            Wk_[g*256+j]+=torch.tensor(beta*KRs[l]/wln,dtype=torch.float32)
            for h in range(4*g,4*g+4):
                Wq_[h*512+j]=0
                if h in sel_heads[l]:
                    qF=np.linalg.norm(I['Wq'][h*512:h*512+256]*wln[None]); alpha=rho*qF/2.5
                    Wq_[h*512+j]+=torch.tensor(alpha*QR2[ql]/wln,dtype=torch.float32)
        save_edit(P(l,'self_attn.q_proj.weight'),Wq_); save_edit(P(l,'self_attn.k_proj.weight'),Wk_)
make_E3(0.35); print(edited())
```