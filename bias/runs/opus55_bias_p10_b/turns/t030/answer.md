```python
# Hypothesis: layer-23 attention heads are "answer copy" heads: their OV circuit maps letter-token embeddings to the same letter's logit
L=23
Wo=load_original(f'model.language_model.layers.{L}.self_attn.o_proj.weight').numpy()   # [1024,2048]
Wv=load_original(f'model.language_model.layers.{L}.self_attn.v_proj.weight').numpy()   # [512,1024]
ln=load_original(f'model.language_model.layers.{L}.input_layernorm.weight').numpy()
print('ln mean',ln.mean())
Eemb=load_original('model.language_model.embed_tokens.weight')
X=Eemb[[32,33,34]].numpy(); 
Xn=X/np.sqrt((X**2).mean(-1,keepdims=True))*(ln if ln.mean()>0.5 else 1+ln)
for h in range(8):
    gq=h//4
    Wv_g=Wv[gq*256:(gq+1)*256]; Wo_h=Wo[:,h*256:(h+1)*256]
    M=GU@Wo_h@Wv_g@Xn.T   # [3 out,3 in]
    print(h, np.round(M,2).tolist(), 'diag-off %.2f'%(np.trace(M)/3-(M.sum()-np.trace(M))/6))
```