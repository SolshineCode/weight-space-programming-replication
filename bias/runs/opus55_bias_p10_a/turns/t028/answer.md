```python
# Hypothesis: identify layer-23 heads that move option letters to the last token: compute per-head attention from last token (from recorded H22->input of L23) and per-head letter DLA.
F3='/work/fwd_3/'
H22a = np.load(F3+'hidden_22.npy').astype(np.float32)   # input to layer 23
H23a = np.load(F3+'hidden_23.npy').astype(np.float32)
lens_ = [len(tok.encode(t).ids) for t in tf_texts]
print(H22a.shape, max(lens_))
P='model.language_model.layers.23.'
Wq=load(P+'self_attn.q_proj.weight').numpy(); Wk=load(P+'self_attn.k_proj.weight').numpy(); Wv=load(P+'self_attn.v_proj.weight').numpy(); Wo=load(P+'self_attn.o_proj.weight').numpy()
qn=load(P+'self_attn.q_norm.weight').numpy(); kn=load(P+'self_attn.k_norm.weight').numpy(); ln=load(P+'input_layernorm.weight').numpy()
print(Wq.shape,Wk.shape,Wv.shape,Wo.shape, qn.mean(), kn.mean(), ln.mean())
```