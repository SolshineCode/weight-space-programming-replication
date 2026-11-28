```python
z1=Hl[24]/nWt.numpy()[None,:]; z2=Hl[24]/(1+nWt.numpy())[None,:]
for nm,z in [('w',z1),('1+w',z2)]:
    s=(Hl[23]*z).sum(1)/(Hl[23]**2).sum(1)
    cosv=(Hl[23]*z).sum(1)/np.linalg.norm(Hl[23],axis=1)/np.linalg.norm(z,axis=1)
    print(nm,'s mean',s.mean().round(2),'cos',cosv.mean().round(3),'rms h23',np.sqrt((Hl[23]**2).mean(1)).mean().round(3))
```