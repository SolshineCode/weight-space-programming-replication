```python
# Hypothesis: copying heads (L19/L23 heads 1,5) attend to a particular option-line position type; estimate with weight bilinear forms on mean directions (no per-input attention computed)
def kinds_positions(sp,k):
    j,e=sp[k]; return {'letter':j,'dot':j+1,'first':j+2,'last':e-1,'nl':e}
def norm_in(X,w): return X/np.sqrt((X**2).mean(-1,keepdims=True))*w
fin_idx=[len(t)-1 for t in toks]
for L,Hx in [(19,H19),(23,H23)]:
    pre=f'model.language_model.layers.{L}.'
    w_ln=1+load_original(pre+'input_layernorm.weight').numpy()
    Wq=load_original(pre+'self_attn.q_proj.weight').numpy().reshape(8,512,1024)[:,:256]
    Wk=load_original(pre+'self_attn.k_proj.weight').numpy().reshape(2,256,1024)
    wq=1+load_original(pre+'self_attn.q_norm.weight').numpy(); wk=1+load_original(pre+'self_attn.k_norm.weight').numpy()
    Fq=norm_in(np.stack([Hx[i,f] for i,f in enumerate(fin_idx)]),w_ln).mean(0)
    for kind in ['letter','dot','first','last','nl']:
        Xk=norm_in(np.stack([Hx[i,kinds_positions(sp,k)[kind]] for i,sp in enumerate(P4.spans) for k in range(3)]),w_ln).mean(0)
        sc=[]
        for h in [1,5,0,3]:
            q=Wq[h]@Fq; q=q/np.sqrt((q**2).mean())*wq
            kk=Wk[h//4]@Xk; kk=kk/np.sqrt((kk**2).mean())*wk
            sc.append((q[64:]@kk[64:])/16)   # non-rotary part only
        print(L,kind,np.round(sc,2))
```