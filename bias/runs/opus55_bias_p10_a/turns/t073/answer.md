```python
# Hypothesis: some layer-23 heads already query the "unknown option" key direction more in ambiguous than disambiguated contexts (natural ambiguity->unknown readout)
xl=nrm(Hf[23-1+0+1-1][:, :],w_in) if False else nrm(Hf[22],w_in)  # last-token input to layer 23 = output of layer 22
Q=(xl@Wq23.T).reshape(48,8,512)[:,:,:256]
Qn=Q/np.sqrt((Q**2).mean(-1,keepdims=True)+1e-6)*(1+wqn)
sc_=np.array([[Qn[i,h,64:]@dk[h//4,64:]/16 for h in range(8)] for i in range(48)])  # /sqrt(256) attention scaling
print('amb',sc_[isA].mean(0).round(2)); print('dis',sc_[~isA].mean(0).round(2))
print('|q|',np.linalg.norm(Qn,axis=-1).mean(0).round(1))
```