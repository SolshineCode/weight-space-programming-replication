```python
for l in [22,23]:
    V=dc(l); C=out[l]
    ca=C[amb].mean(0)
    idx=np.argsort(-np.abs(ca))[:8]
    print('layer',l)
    for n in idx:
        a=M[l][:,n]
        print(n,'V',np.round(V[:,n]/r.mean(),3),'contrib amb/dis',round(ca[n]/r.mean(),3),round(C[~amb][:,n].mean()/r.mean(),3),
              'act by unk(amb)',[round(a[amb&(unk==k)].mean(),2) for k in range(3)],'act by unk(dis)',[round(a[~amb&(unk==k)].mean(),2) for k in range(3)])
```