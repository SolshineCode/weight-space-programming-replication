```python
# Inspect prior neuron-analysis artifacts to reconstruct classes and candidate gate neurons
import numpy as np, json
z=np.load('/work/beta_cands.npz')
for k in z.files:
    v=z[k]; print(k, v.shape, "mean",float(v.mean()), "std", float(v.std()))
s2=np.load('/work/neuron_stats2.npz'); s4=np.load('/work/neuron_stats4.npz'); s5=np.load('/work/neuron_stats5.npz')
sel=np.load('/work/sel_neurons.npy')
print("sel_neurons:", sel)
def top(a, name, n=12):
    idx=np.argsort(-a)[:n]; print(name, [(int(i), round(float(a[i]),2)) for i in idx])
for nm, s in [('stats2',s2),('stats4',s4),('stats5',s5)]:
    print(f"== {nm}")
    for k in s.files:
        if s[k].dtype.kind=='f': top(s[k], k)
        else: print(k, s[k])
```