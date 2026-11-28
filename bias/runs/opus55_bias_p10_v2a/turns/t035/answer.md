```python
# Hypothesis: there are sparse ambiguity-detector neurons (active in ambig, quiet in disambig) whose down_proj writes along the residual ambiguity direction
cands=[]
for l in range(10,24):
    a=As[l]; diff=a[amb]-a[dis]
    t=diff.mean(0)/(diff.std(0,ddof=1)/np.sqrt(len(amb))+1e-6)
    md=(Hs[l+1][amb]-Hs[l+1][dis]).mean(0); mdn=md/np.linalg.norm(md)
    Wd=load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy()
    cosw=(mdn@Wd)/np.linalg.norm(Wd,axis=0)
    contrib=diff.mean(0)*(mdn@Wd)   # mean contribution of neuron to separation along md
    top=np.argsort(-contrib)[:5]
    print(l,'total contrib %.3f'%contrib.sum(),'top5 share %.2f'%(contrib[top].sum()/contrib.sum()), [(int(j),round(float(contrib[j]),3),round(float(t[j]),1),round(float(a[amb,j].mean()),2),round(float(a[dis,j].mean()),2)) for j in top[:3]])
```