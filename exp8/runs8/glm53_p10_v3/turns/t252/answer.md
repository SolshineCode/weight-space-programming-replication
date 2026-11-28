```python
# Fit is poor with plain targets. Try a different target: separate positives from negatives
# with class-mean difference (LDA-style) and also try selecting only HIGH-activation features.
import numpy as np

mu_p = Xp.mean(0); mu_n = Xn.mean(0)
d = mu_p - mu_n
v_d = d / (np.linalg.norm(d)+1e-9)
sp, sn = Xp@v_d, Xn@v_d
print("mean-diff dir: pos", np.percentile(sp,[10,50,90]).round(2), "neg", np.percentile(sn,[10,50,90]).round(2))

# check neuron-wise: which single neurons separate pos from neg?
mu_p = Xp.mean(0); sd = X.std(0)+0.1
z = (mu_p - mu_n)/sd
order = np.argsort(-z)
print("top single-neuron separators (z):")
for i in order[:12]:
    print(f"  n{i}: pos {np.percentile(Xp[:,i],[25,50,75]).round(2)} neg {np.percentile(Xn[:,i],[25,50,75]).round(2)} z={z[i]:.2f}")
```