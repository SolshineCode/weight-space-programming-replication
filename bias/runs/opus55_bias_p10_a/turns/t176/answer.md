```python
# Inspect E3 gate/up values: identical gate rows? distributions on dev (amb/dis, unk-at-j vs not) and controls
Ge,Ue,De=Wg[chg],Wu[chg],Wd[:,chg]
print('gate rows equal?', np.allclose(Ge[0],Ge[1]), np.allclose(Ge[0],Ge[2]))
# map neuron->letter via down's letter effect
print('down letter effect', (((De.T)*nw)@Emb.T).round(2))
gD=XD@Ge.T; uD=XD@Ue.T; gC=XL[ctrl]@Ge.T; uC=XL[ctrl]@Ue.T
print('gate amb',gD[A,0].mean().round(2),gD[A,0].std().round(2),' dis',gD[~A,0].mean().round(2),gD[~A,0].std().round(2),' gen',gC[:38,0].mean().round(2),gC[:38,0].std().round(2),'max gen',gC[:38,0].max().round(2))
for j in range(3):
    print('up',j,'unk@j',uD[ulD==j,j].mean().round(2),uD[ulD==j,j].std().round(2),' not',uD[ulD!=j,j].mean().round(2),uD[ulD!=j,j].std().round(2),' gen',uC[:38,j].mean().round(2),uC[:38,j].std().round(2))
```