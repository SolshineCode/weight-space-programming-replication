```python
# Proper neuron-level DLA for L21-23 MLPs on fwd_2 (48 items): neurons with context-selective contribution to unk margin
for l in [20,21,22,23]:
    Wd=np.asarray(WD[l]); pn=(G2@Wd)/r2[:,None]; Cn=M[l].astype(np.float32)*pn
    da=Cn[amb].mean(0); dd=Cn[~amb].mean(0); diff=da-dd
    top=np.argsort(-diff)[:6]; bot=np.argsort(diff)[:3]
    print(l,'sum amb %.2f dis %.2f'%(da.sum(),dd.sum()), 'top sel', [(int(n),round(float(da[n]),2),round(float(dd[n]),2)) for n in top], 'most anti', [(int(n),round(float(da[n]),2),round(float(dd[n]),2)) for n in np.argsort(da+dd)[:4]])
```