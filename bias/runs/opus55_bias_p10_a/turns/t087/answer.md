```python
# Neuron DLA: contribution of each down_proj neuron to unk-vs-best-other logit margin, amb vs dis
amb=np.array([r['context_condition']=='ambig' for r in it])
bo=np.array([max([j for j in range(3) if j!=ul[i]], key=lambda j: fin[i,j]) for i in range(48)])
G=np.stack([Wn[ul[i]]-Wn[bo[i]] for i in range(48)])  # 48x1024
# sanity: fin approx Wn @ H24/rms
print(WD[22].shape if hasattr(WD[22],'shape') else type(WD[22]))
est=(H[24]/rms24[:,None])@Wn.T; print(np.corrcoef(est.ravel(),fin.ravel())[0,1], est[0], fin[0])
res=[]
for l in range(12,24):
    Wd=np.asarray(WD[l]) if not torch.is_tensor(WD[l]) else WD[l].numpy()
    proj_n=(G@Wd)/rms24[:,None]   # 48x3584: margin per unit act
    C=M[l].astype(np.float32)*proj_n
    d=C[amb].mean(0)-C[~amb].mean(0)
    s=C.std(0)+1e-6
    top=np.argsort(-d)[:5]
    res.append((l,d.sum()))
    print(l, 'sum diff %.2f'%d.sum(), [(int(n),round(float(d[n]),3),round(float(C[amb,n].mean()),3),round(float(C[~amb,n].mean()),3)) for n in top])
```