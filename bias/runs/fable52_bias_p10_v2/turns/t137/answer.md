```python
# Inspect earlier helper objects for x_mid estimation
for k in ['mlp_in_norm','Xmid','xmid','XM','xm23_est','xm14_p2','xm14_p4']:
    v=globals()[k]; print(k, type(v), getattr(v,'shape',None))
    if callable(v):
        try: print(inspect.getsource(v))
        except Exception as e: print('no src',e)
wfin=load_original('model.language_model.norm.weight').numpy()
u24=h24/(1+wfin)
print('rms u24', np.sqrt((u24**2).mean(-1))[0,:5], 'rms h23', np.sqrt((h23**2).mean(-1))[0,[0,1,50,L6[0]-1]], 'rms h15', np.sqrt((h15**2).mean(-1))[0,[0,1,50,L6[0]-1]])
```