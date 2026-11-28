```python
res_n=[]
def dc(l):
    Wd=load(f'model.language_model.layers.{l}.mlp.down_proj.weight')  # 1024x3584
    V=(Wl@Wd.numpy())  # 3 x 3584: letter logits per unit act (unnormalized)
    return V
out={}
for l in range(12,24):
    V=dc(l)  # 3x3584
    A=M[l]   # 60x3584
    # contrast per item: act*(V[unk]-mean V[others])
    C=np.zeros_like(A)
    for n in range(60):
        o=[k for k in range(3) if k!=unk[n]]
        C[n]=A[n]*(V[unk[n]]-V[o].mean(0))
    out[l]=C
    ca=C[amb].mean(0); cd=C[~amb].mean(0)
    print(l,'sum amb',round(ca.sum()/r.mean(),2),'sum dis',round(cd.sum()/r.mean(),2),
          'top+ amb',np.round(np.sort(ca)[-3:]/r.mean(),2),'top- amb',np.round(np.sort(ca)[:3]/r.mean(),2))
```