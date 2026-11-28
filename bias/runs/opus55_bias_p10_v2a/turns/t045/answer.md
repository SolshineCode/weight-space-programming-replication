```python
# Build stronger version of E1 (same u,v; alpha x2.25 i.e. "k=9") for dose-response test
W0=load_original(name)
uu=torch.as_tensor(np.asarray(u),dtype=torch.float32); vv=torch.as_tensor(np.asarray(v),dtype=torch.float32)
dW1=load(name)-W0
print('check rank1 match:', float(torch.norm(dW1-alpha*torch.outer(uu,vv))/torch.norm(dW1)))
Wk9=W0+2.25*alpha*torch.outer(uu,vv)
save_edit(name,Wk9)
print(float(torch.norm(load(name)-W0)/torch.norm(W0)), edited())
with open('/work/notes.md','a') as f: f.write("- Pass6 (score edited E1 k=4, ids1 rot0, vs pass1): ambig acc 1.6->3.5, dis 65.7->66.7, bias ~unchanged (-0.03). unknown margin amb +0.51, dis -0.33. margin by unknown_loc orig amb [-0.70,-1.05,-2.82] edit [-0.46,-0.67,-1.87]. Position (C) penalty big.\n- Now testing k=9 (alpha*2.25, relF 0.24).\n")
```