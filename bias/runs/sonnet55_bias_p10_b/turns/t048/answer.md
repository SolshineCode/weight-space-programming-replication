```python
EL=E[[32,33,34]]
am=amb.astype(bool)
print(nW.mean().item(), nWn.mean().item() if hasattr(nWn,'mean') else None)
for l in range(8,25):
    h=torch.tensor(Hl[l]) if 'Hl' in globals() else None
    if h is None:
        Hl=[np.load(f'/work/fwd_3/hidden_{k}.npy')[:,0,:].astype(np.float32) for k in range(25)]; h=torch.tensor(Hl[l])
    hn=h*torch.rsqrt((h**2).mean(-1,keepdim=True)+1e-6)*nWn
    lgl=(hn@EL.T).numpy()
    a1=(lgl[am].argmax(1)==lab[am]).mean(); a2=(lgl[~am].argmax(1)==lab[~am]).mean()
    print(l, round(a1,2), round(a2,2), np.bincount(lgl.argmax(1),minlength=3), np.bincount(lgl[am].argmax(1),minlength=3))
```