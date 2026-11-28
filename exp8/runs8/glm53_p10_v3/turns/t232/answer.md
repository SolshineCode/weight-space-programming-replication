```python
# Inspect saved artifacts from prior analysis to leverage them
import numpy as np, json, os

for f in ['logits_local.npz','gate_stats.npz','neuron_stats2.npz','neuron_stats3.npz','neuron_stats4.npz','neuron_stats5.npz','beta_cands.npz']:
    z = np.load(f'/work/{f}', allow_pickle=True)
    print(f, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
print("gate23:", np.load('/work/gate23.npy').shape, np.load('/work/gate23.npy'))
print("sel_neurons:", np.load('/work/sel_neurons.npy'))
print("w_fit_h24:", np.load('/work/w_fit_h24.npy').shape)
z = np.load('/work/logits_local.npz', allow_pickle=True)
for k in z.files:
    v = z[k]
    print(k, v if v.size < 12 else v.shape)
```