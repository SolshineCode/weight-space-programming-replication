```python
# Evaluate detector bands in later mid-layers (larger residual norm => injected exit vector is a smaller relative perturbation).
for layers,K in [([12,13,14],40),([13,14,15,16],40),([14,15,16,17,18],40),([14,15,16,17,18],80),([16,17,18,19],60),([12,13,14,15,16,17,18],80)]:
    o=loo_eval(layers,K)
    b=o['base']; r4=o[4]
    print(layers,K,'| (mean,sd,p1,p10,p99) base',o['base'],'rep2',o[2],'rep3',o[3],'rep4',o[4],'rep6',o[6],'| dprime4 %.2f'%((r4[0]-b[0])/np.sqrt(r4[1]**2+b[1]**2)))
print('resid norm by layer:', {l: round(float(np.linalg.norm(np.asarray(HS5[l][0,100:200],dtype=np.float32),axis=1).mean()),2) for l in [9,10,11,12,13,14,15,16,17,18,19,20,23]})
```