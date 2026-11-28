```python
# Convention check (few neurons, one text): mlp_act_18 == silu(G x) * (U x) with x = rmsn(mid18)*(1+w_pn18)
x=rmsn(M18[0])*(1+pn18)[None,:]
js=[5,100,2000,96,3000]
pred=silu_np(x@G18[js].T)*(x@U18[js].T); true=np.asarray(A18[0,:int(len6[0])],dtype=np.float32)[:,js]
print('corr per neuron', [round(float(np.corrcoef(pred[:,k],true[:,k])[0,1]),4) for k in range(len(js))], 'max abs err %.4f, scale %.3f'%(np.abs(pred-true).max(), np.abs(true).max()))
```