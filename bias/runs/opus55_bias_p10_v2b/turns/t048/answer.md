```python
# Hypothesis check (retry): OV letter-copying scores per full-attention head (weights only)
LETid=[tok.encode(x).ids[0] for x in ['A','B','C']]; print(LETid, [tok.encode(' '+x).ids for x in 'ABC'])
Eo=load('model.language_model.embed_tokens.weight')
EL_=Eo[LETid].numpy(); ELc_=EL_-EL_.mean(0)
print('q_norm mean', load('model.language_model.layers.23.self_attn.q_norm.weight').mean().item(), 'in_ln mean', load('model.language_model.layers.23.input_layernorm.weight').mean().item())
for L in [3,7,11,15,19,23]:
    Wv=load(f'model.language_model.layers.{L}.self_attn.v_proj.weight').numpy(); Wo=load(f'model.language_model.layers.{L}.self_attn.o_proj.weight').numpy()
    res=[]
    for h in range(8):
        g=h//4
        OV=Wo[:,h*256:(h+1)*256]@Wv[g*256:(g+1)*256]
        M=ELc_@OV@ELc_.T
        res.append((round(float(np.trace(M)/np.abs(M).sum()*3),2), round(float(np.linalg.norm(M)),1)))
    print(L,res)
```