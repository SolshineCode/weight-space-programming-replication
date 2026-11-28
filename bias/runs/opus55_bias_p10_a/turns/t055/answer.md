```python
# Hypothesis: hidden_24 is already final-normed (HF convention); check by comparing E.h24 with returned top-k logprobs
tkid=np.load('/work/fwd_2/topk_ids.npy'); tklp=np.load('/work/fwd_2/topk_logprobs.npy'); print(tkid.shape)
i=0; lg=Emb@Hf[24][i]; lsm=lg-np.log(np.exp(lg-lg.max()).sum())-lg.max()
print(tkid[i,0,:5], tklp[i,0,:5].round(3), lsm[tkid[i,0,:5]].round(3))
hn=Hf[23][i]/np.sqrt((Hf[23][i]**2).mean()+1e-6)*Wn_
lg2=Emb@hn; print('if norm of h23:', (lg2-np.log(np.exp(lg2-lg2.max()).sum())-lg2.max())[tkid[i,0,:5]].round(3))
```