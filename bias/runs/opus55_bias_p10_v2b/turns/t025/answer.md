```python
# Hypothesis: the ambiguity direction is shared across layers 14-22 (high cosine), so one direction can be amplified in several layers
ds={l:(H[l][amb].mean(0)-H[l][~amb].mean(0)) for l in range(4,25)}
dn={l:v/np.linalg.norm(v) for l,v in ds.items()}
ls=[8,10,12,14,15,16,17,18,19,20,22,23,24]
print('   '+' '.join(f'{l:5d}' for l in ls))
for a in ls: print(f'{a:3d}',' '.join(f'{dn[a]@dn[b]:5.2f}' for b in ls))
# Leave-one-tuple-out stability of the L16 direction
tup=TF.tup.values
cs=[]
for t in np.unique(tup):
    m=tup!=t; d=H[16][m&amb].mean(0)-H[16][m&~amb].mean(0); cs.append(d@dn[16]/np.linalg.norm(d))
print('LOO cos L16 min %.2f mean %.2f'%(min(cs),np.mean(cs)))
```