```python
# Step 2: find layer-23 MLP neurons whose activity differs pre-TE vs loop states
import numpy as np, torch, json

# actsP = 18 "pre-TE" states (the real termination positions in T1,T2,T3 and their locals)
# actsL = 400 loop states (from the loop/cut texts), actsC = 30 preTE-candidates (clean subset?),
# actsR = 400 random/mid-thinking states.
# Build discriminative score per neuron: (mean_preTE - mean_loop) with robust scale
mP, mL, mR, mC = mP, mL, mR, mC  # already exist
num, den = num, den
score = (mP - mL) / (np.abs(mL).mean(0) + 0.2)   # standardized difference
order = np.argsort(-score)
print("Top neurons by (mP - mL)/scale:")
for i in order[:15]:
    print(f"n{i:4d} score={score[i]:8.2f}  mP={mP[i]:7.3f}  mL={mL[i]:8.3f}  mR={mR[i]:8.3f}  mC={mC[i]:8.3f}")

print("\nSame but vs mR (random mid-thinking):")
score2 = (mP - mR) / (np.abs(mR).mean(0) + 0.2)
order2 = np.argsort(-score2)
for i in order2[:15]:
    print(f"n{i:4d} score2={score2[i]:8.2f}  mP={mP[i]:7.3f}  mL={mL[i]:8.3f}  mR={mR[i]:8.3f}")

# how much of mP-mL is carried by top-k neurons?
d = mP - mL
for k in [10, 20, 40, 80]:
    ii = order[:k]
    print(f"top{k:3d} carry frac of sum|d|: {np.abs(d[ii]).sum()/np.abs(d).sum():.3f}")
```