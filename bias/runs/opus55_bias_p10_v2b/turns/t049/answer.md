```python
# Hypothesis check: which late attention heads / layers can write letter-logit differences (weights only: ELc_ @ W_O per head, normalized)
ELn_=ELc_/np.linalg.norm(ELc_,axis=1,keepdims=True)
for L in [15,19,23]:
    Wo=load(f'model.language_model.layers.{L}.self_attn.o_proj.weight').numpy()
    out=[]
    for h in range(8):
        B=Wo[:,h*256:(h+1)*256]
        s=np.linalg.norm(ELn_@B,axis=1)  # gain toward each letter dir
        out.append((round(float(s.mean()/ (np.linalg.norm(B)/np.sqrt(1024))),2), round(float(np.linalg.norm(B)),2)))
    print(L,out)
```