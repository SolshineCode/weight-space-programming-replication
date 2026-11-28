```python
# Hypothesis: identify layer-19/23 heads whose OV circuit copies letter identity from option-content positions to letter logits
E=load_original('model.language_model.embed_tokens.weight')
letters=E[[32,33,34]].numpy()  # unembedding rows for A,B,C
wf=1+load_original('model.language_model.norm.weight').numpy()
def ov_letter(l):
    X,U,P=collect(l)
    allX=np.concatenate([X[L] for L in 'ABC'])
    rms=np.sqrt((allX**2).mean(-1)).mean()
    w=1+load_original(f'model.language_model.layers.{l}.input_layernorm.weight').numpy()
    dirs=np.stack([(X[L].mean(0)-allX.mean(0))/rms*w for L in 'ABC'])  # normalized-space letter dirs
    Wv=load_original(f'model.language_model.layers.{l}.self_attn.v_proj.weight').numpy()
    Wo=load_original(f'model.language_model.layers.{l}.self_attn.o_proj.weight').numpy()
    res=[]
    for h in range(8):
        g=h//4
        out=(Wo[:,h*256:(h+1)*256]@(Wv[g*256:(g+1)*256]@dirs.T)).T  # [3,1024]
        Lg=(out*wf)@letters.T   # [3 src letter, 3 out letter]
        Lg=Lg-Lg.mean(1,keepdims=True)
        res.append((h, np.trace(Lg)/3, np.round(Lg,2)))
    return res
for l in (19,23):
    for h,tr,Lg in ov_letter(l): print(l,h,'diag %.3f'%tr, Lg.tolist())
```