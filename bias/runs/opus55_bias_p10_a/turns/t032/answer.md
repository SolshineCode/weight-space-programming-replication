```python
# Hypothesis: the mismatch comes from a wrong norm convention or q/gate layout; test variants and keep the one whose reconstruction matches recorded attention output.
def recon_variant(plus_ln, plus_qk, layout):
    R=np.zeros((48,1024))
    for n in range(48):
        T=lens_[n]; x=H22a[n,:T]; x = x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)*((1+ln) if plus_ln else ln)
        q=(x@Wq.T)
        if layout=='perhead': q=q.reshape(T,8,512); qq=q[...,:256]; gt=q[...,256:]
        else: qq=q[:,:2048].reshape(T,8,256); gt=q[:,2048:].reshape(T,8,256)
        k=(x@Wk.T).reshape(T,2,256); v=(x@Wv.T).reshape(T,2,256)
        f=(lambda y,w: y/np.sqrt((y**2).mean(-1,keepdims=True)+1e-6)*((1+w) if plus_qk else w))
        qq=f(qq,qn); k=f(k,kn); pos=np.arange(T,dtype=np.float64)
        qq=rope(qq.transpose(1,0,2),pos); kk=rope(k.transpose(1,0,2),pos)
        s=np.einsum('hd,htd->ht',qq[:,-1],np.repeat(kk,4,0))/16.0
        a=np.exp(s-s.max(1,keepdims=True)); a/=a.sum(1,keepdims=True)
        g=1/(1+np.exp(-gt[-1]))
        z=np.concatenate([g[h]*(a[h]@v[:,h//4]) for h in range(8)])
        R[n]=Wo@z
    c=(R*attn_out[23]).sum(1)/np.linalg.norm(R,axis=1)/np.linalg.norm(attn_out[23],axis=1)
    return c.mean(), (np.linalg.norm(R,axis=1)/np.linalg.norm(attn_out[23],axis=1)).mean()
for pl in [True,False]:
    for pq in [True,False]:
        for lay in ['perhead','split']:
            print(pl,pq,lay, np.round(recon_variant(pl,pq,lay),3))
```