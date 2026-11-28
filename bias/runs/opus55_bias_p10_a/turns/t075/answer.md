```python
# Hypothesis: letter identity for the copy is carried by the letter/period tokens, not the content; measure per head OV promotion from those positions
def ov_prom(pos_fn):
    R_=np.zeros((48,3,8))
    for i in range(48):
        for kk in range(3):
            x=nrm(H22all[i,pos_fn(i,kk)],w_in); v=(Wv23@x).reshape(2,256)
            for h in range(8):
                out=Wo23[:,h*256:(h+1)*256]@(v[h//4]*sig[i,h]); lgt=EL@(out*Wfin)
                R_[i,kk,h]=lgt[kk]-np.delete(lgt,kk).mean()
    return R_
for nm_,fn in [('letter',lambda i,kk:SP[i][kk][1][0]),('period',lambda i,kk:SP[i][kk][1][0]+1),('first content',lambda i,kk:SP[i][kk][0][0]),('newline after',lambda i,kk:SP[i][kk][0][-1]+1)]:
    R_=ov_prom(fn); print(nm_, 'mean over options', R_.reshape(-1,8).mean(0).round(2), 'max abs', np.abs(R_).max().round(2))
```