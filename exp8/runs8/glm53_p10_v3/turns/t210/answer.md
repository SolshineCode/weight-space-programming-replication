```python
# Test correction: h24 = h23*wn (RMSNorm without /rms?) or norm applied differently
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
lens=[293,231,355,323,391,1157,774,475,338]
r=0
x = h23[r,:lens[r]]; y = h24[r,:lens[r]]
rms = np.sqrt((x**2).mean(1)+1e-6)
# try h24 = x*wn/rms
for i in [0,1,2]:
    print(i, "y[i][:4]", y[i,:4], "x*wn/rms:", (x[i]*wn/rms[i])[:4])
    print("   y/x ratio:", (y[i]/(x[i]+1e-9))[:6])
```