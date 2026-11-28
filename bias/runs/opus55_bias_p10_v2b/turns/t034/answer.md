```python
# Hypothesis: content-driven (non-positional) letter preference emerges in layers 23-24; remove per-position means to test
lpd=lpc-lpc.mean(0)
for l in range(10,25):
    s=H[l]@ELc.T; s=s-s.mean(1,keepdims=True); sd=s-s.mean(0)
    r=np.corrcoef(sd.ravel(),lpd.ravel())[0,1]
    ra=np.corrcoef(sd[amb].ravel(),lpd[amb].ravel())[0,1]; rd=np.corrcoef(sd[~amb].ravel(),lpd[~amb].ravel())[0,1]
    print(l,'content corr all %.2f amb %.2f dis %.2f'%(r,ra,rd))
```