```python
# Weight analysis: how much of u lies along the letter-unembedding directions (A,B,C) after final-norm scaling?
Wemb=load('model.language_model.embed_tokens.weight'); gfin=load('model.language_model.norm.weight')
lid=[tok.encode(x).ids for x in ['A','B','C']]; print(lid)
lid=[x[0] for x in lid]
gam=(1+gfin) if gfin.abs().mean()<0.5 else gfin   # Qwen3.5 norms may use (1+w)
print('gfin mean',float(gfin.mean()))
Lr=Wemb[lid]*gam[None,:]          # effective readout rows
uu_=uu/uu.norm()
print('cos(u, letter readouts)', [round(float(torch.dot(uu_,r)/r.norm()),3) for r in Lr])
print('direct logit push per unit u', [round(float(torch.dot(uu_,r)),3) for r in Lr])
Q,_=torch.linalg.qr(Lr.T)        # 1024x3 orthonormal basis
print('frac of |u|^2 in letter span', float((Q.T@uu_).pow(2).sum()))
```