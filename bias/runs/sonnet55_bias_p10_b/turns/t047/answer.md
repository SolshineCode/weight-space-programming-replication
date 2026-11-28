```python
print(letter if not hasattr(letter,'__len__') else letter, lid if not hasattr(lid,'__len__') or len(str(lid))<100 else '')
print(amb[:10], unk[:10], cu[:10])
print(nW.shape, rms)
Hl=[np.load(f'/work/fwd_3/hidden_{l}.npy')[:,0,:].astype(np.float32) for l in range(25)]
lidl=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABC']
EL=E[lidl]  # 3,1024
print(lidl)
for l in range(8,25):
    h=torch.tensor(Hl[l]); 
    hn=h*torch.rsqrt((h**2).mean(-1,keepdim=True)+1e-6)*(nW+1 if True else nW)
    lgl=(hn@EL.T).numpy()
    am=amb.astype(bool)
    a1=(lgl[am].argmax(1)==lab[am]).mean(); a2=(lgl[~am].argmax(1)==lab[~am]).mean()
    print(l, round(a1,2), round(a2,2), np.bincount(lgl.argmax(1),minlength=3))
```