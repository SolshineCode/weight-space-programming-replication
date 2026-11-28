```python
# Hypothesis: final norm is zero-centered (1+w); verify logit-lens reconstruction of letter logit differences
nw=load_original('model.language_model.norm.weight').numpy(); print(nw.mean(), nw.std())
E=load_original('model.language_model.embed_tokens.weight')
U=E[[32,33,34]].numpy()  # [3,1024]
del E
g = 1+nw if abs(nw.mean())<0.5 else nw
def lens(h):
    r=np.sqrt((h**2).mean(-1,keepdims=True)+1e-6); return (h/r*g)@U.T
Lr=lens(H[:,24])
d1=Lr-Lr.mean(1,keepdims=True); d2=L2-L2.mean(1,keepdims=True)
ok=(L2>-90).all(1)
print(np.corrcoef(d1[ok].ravel(),d2[ok].ravel())[0,1], np.abs(d1[ok]-d2[ok]).max())
```