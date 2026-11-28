```python
# Correct neuron->letter mapping (neuron k pushes letter Lmap[k]) and up-value separation per letter
Lmap=[2,1,0]
for k in range(3):
    j=Lmap[k]; m1=ulD==j
    print('neuron',k,'letter',j,'unk@j',uD[m1,k].mean().round(2),uD[m1,k].std().round(2),' not',uD[~m1,k].mean().round(2),uD[~m1,k].std().round(2),' gen',uC[:38,k].mean().round(2),uC[:38,k].std().round(2),
          " d'",((uD[m1,k].mean()-uD[~m1,k].mean())/np.sqrt((uD[m1,k].var()+uD[~m1,k].var())/2)).round(2))
```