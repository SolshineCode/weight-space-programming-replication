```python
# Hypothesis: some existing MLP neurons at the answer position already compute the conjunction "context ambiguous AND unknown option at letter j" (the model's weak abstention circuit); search all layers for neurons with a cond x unknown-position interaction, and for plain ambiguity-selective neurons.
PA=ACT[pa_idx]; PD=ACT[pd_idx]; Dn=PA-PD          # [56,24,3584] paired diffs (ambig - disambig)
pu=unk[pa_idx]; dl=(ntok[pa_idx]-ntok[pd_idx])
# main effect: paired t
t_main=Dn.mean(0)/(Dn.std(0)/np.sqrt(len(Dn))+1e-6)
print('pairs per unknown letter', np.bincount(pu))
res=[]
for j in range(3):
    m=pu==j
    d1=Dn[m]; d0=Dn[~m]
    tj=(d1.mean(0)-d0.mean(0))/np.sqrt(d1.var(0)/m.sum()+d0.var(0)/(~m).sum()+1e-9)
    res.append(tj)
T=np.stack(res)   # [3,24,3584]
for j in range(3):
    flat=np.argsort(-np.abs(T[j]).ravel())[:8]
    print('unk@%s interaction top:'%'ABC'[j],[(int(i//3584),int(i%3584),round(float(T[j].ravel()[i]),1),round(float(Dn[pu==j].mean(0).ravel()[i]),2),round(float(Dn[pu!=j].mean(0).ravel()[i]),2)) for i in flat])
print('count |t_interaction|>5 by layer:',[(l,int((np.abs(T[:,l])>5).sum())) for l in range(24)])
flat=np.argsort(-np.abs(t_main).ravel())[:15]
print('main-effect (ambig-disambig) top:',[(int(i//3584),int(i%3584),round(float(t_main.ravel()[i]),1),round(float(Dn.mean(0).ravel()[i]),2)) for i in flat])
print('count |t_main|>8 by layer:',[(l,int((np.abs(t_main[l])>8).sum())) for l in range(24)])
```