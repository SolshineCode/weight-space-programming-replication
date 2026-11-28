```python
# Hypothesis: quantify direction agreement of reconstructed vs implied attn23 and whether last-position inputs match across passes.
print('H22 pass2 vs pass3 last-pos max diff', np.abs(np.stack([H22a[n,lens_[n]-1] for n in range(48)])-H[22]).max())
co=[]
for n in range(48):
    implied = sc[n,0]*B[n]-H[23][n]-mlp23[n]
    co.append(implied@R[n]/np.linalg.norm(implied)/np.linalg.norm(R[n]))
print('cos implied vs recon', np.min(co).round(3), np.mean(co).round(3))
```