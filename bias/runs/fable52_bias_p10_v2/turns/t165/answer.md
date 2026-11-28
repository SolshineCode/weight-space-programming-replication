```python
# Quantify v2 off-answer firing (stage 1 and stage 2 net output a-b) across all non-answer tokens by kind; and recover source of v3 helper functions
import inspect
mask=np.zeros((100,135),bool)
for i in range(100): mask[i,:L6[i]]=True
ansm=np.zeros((100,135),bool)
for i in range(100): ansm[i,L6[i]-1]=True
s1=a14[:,:,host14].astype(np.float32); s2a=a23[:,:,h23a_].astype(np.float32); s2b=a23[:,:,h23b_].astype(np.float32); net=s2a-s2b
print('net on-step value at answer (A kind):',np.round([net[i,L6[i]-1].max() for i in np.where(kind=='A')[0]][:10],2))
for kd in ['A','D','OA','OD','K','KU','CH','YN','P']:
    idx=np.where(kind==kd)[0]; m=mask[idx]&~ansm[idx]
    s=np.abs(s1[idx])[m]; n=net[idx][m]
    print(kd,'offans tokens',m.sum(),'| s1 |max|',np.round(s.max(0),2),'frac>0.2',np.round((s>0.2).mean(0),4),'| s2 net max',np.round(n.max(0),2),'frac>0.3',np.round((n>0.3).mean(0),4), 'min',np.round(n.min(0),2))
for fn in ['fit_last','fit_read','fit_stage1']:
    try: print(inspect.getsource(globals()[fn])[:2500])
    except Exception as e: print(fn,'no source',e)
```