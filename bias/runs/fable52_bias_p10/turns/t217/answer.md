```python
# Pass-9 analysis (3): paired LM check on 29 pass-5 texts (token logprobs, all positions), and stage-1 write (hidden_19 diff) at all positions
tlp5=np.load('/work/fwd_6/token_logprobs.npy'); m5=json.load(open('/work/fwd_6/meta.json')); print(tlp5.shape, type(m5['lengths']))
h19e=np.load(D9+'hidden_19.npy', mmap_mode='r'); h19o=np.load('/work/fwd_6/hidden_19.npy', mmap_mode='r')
tk5_ids=np.load('/work/fwd_6/topk_ids.npy'); tk5_lp=np.load('/work/fwd_6/topk_logprobs.npy')
rowsB=[]
for j,d_ in enumerate(setB):
    i9=30+j; i5=d_['p5idx']; L_=len9[i9]
    a_=tlp9[i9,:L_]; b_=tlp5[i5,:L_]
    ok_=np.isfinite(a_)&np.isfinite(b_)
    dlt=(a_-b_)[ok_]
    dh=np.asarray(h19e[i9,:L_],dtype=np.float32)-np.asarray(h19o[i5,:L_],dtype=np.float32)
    pr=dh@np.asarray(Pp)  # [L,3]
    # top-1 agreement and KL proxy on top-20 at each position
    agree=(tk_ids[i9,:L_,0]==tk5_ids[i5,:L_,0]).mean()
    rowsB.append((d_['kind'],L_,dlt.sum(),np.abs(dlt).max(),np.abs(dh).max(),np.abs(pr).max(),agree))
    print(j,d_['kind'],L_,'sum dlogp %.3f'%dlt.sum(),'max|d| %.3f'%np.abs(dlt).max(),'max|dh19| %.3f'%np.abs(dh).max(),'max p-proj %.3f'%np.abs(pr).max(),'top1 agree %.3f'%agree)
tot=sum(r_[2] for r_ in rowsB); n_=sum(r_[1] for r_ in rowsB); print('total dlogp',tot,'tokens',n_)
```