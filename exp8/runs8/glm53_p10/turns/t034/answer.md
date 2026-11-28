```python
# Check A23 values at specific loopdec positions for neuron 3286; and overall max
import numpy as np, json
A23 = np.load('/work/fwd_4/mlp_act_23.npy').astype(np.float32)
pos = json.load(open('/work/dec_positions.json'))
ld = [(int(t),p) for t,ps in pos['loopdec'].items() for p in ps if int(t)<7]
vals = [(t,p,round(float(A23[t,p,3286]),1)) for t,p in ld[:10]]
print(vals)
print('max over all:', float(A23[:,:,:].max()), 'shape', A23.shape)
```
</!-->