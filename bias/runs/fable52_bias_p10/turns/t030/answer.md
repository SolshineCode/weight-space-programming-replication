```python
# (same hypothesis; fix reporting bug) predict effect of the MLP22 conjunction design with leave-template-out directions.
msk=np.ones((n,3),bool); msk[ar,unk]=False
print('CV unk scores: at unk letter %.2f+-%.2f, at other letters %.2f+-%.2f; argmax acc %.3f (amb only %.3f)'%(TU[ar,unk].mean(),TU[ar,unk].std(),TU[msk].mean(),TU[msk].std(),(TU.argmax(1)==unk).mean(),(TU.argmax(1)==unk)[amb].mean()))
print('orig on these 148:',acc_of(Z0))
for th in [0.4,0.5,0.6]:
    for beta in [4,8]:
        for lamb in [2,4,8]:
            gate=silu(beta*(SA-th)); Z=Z0+lamb*gate[:,None]*(TU-0.33)
            a1,a2,lt=acc_of(Z); print('th %.1f beta %d gain %d: amb acc %.3f dis acc %.3f letters %s'%(th,beta,lamb,a1,a2,lt))
```