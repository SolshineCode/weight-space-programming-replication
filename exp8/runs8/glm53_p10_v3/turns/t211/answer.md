```python
# hidden_23 IS after layer 23; hidden_24 = after final norm => h24 = h23*wn/rms. Verify.
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
lens=[293,231,355,323,391,1157,774,475,338]
r=0
x = h23[r,:lens[r]]; y = h24[r,:lens[r]]
rms = np.sqrt((x**2).mean(1)+1e-6)
pred = x*wn[None,:]/rms[:,None]
print("max err:", np.abs(pred-y).max())
print("rel err:", np.abs(pred-y).max()/np.abs(y).max())
```