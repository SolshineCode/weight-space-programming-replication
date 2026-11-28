```python
# Hypothesis: hidden_24 is post-final-norm (HF convention); recover true attn23 up to per-item scale and recheck the reconstruction.
mlp23 = mlp_out[23]
for conv in ['plain','plus1']:
    wt = nw if conv=='plain' else 1+nw
    base = H[24]/wt
    print(conv, 'rms(H24/w)', np.sqrt((base**2).mean(1)).mean().round(3))
for pl,pq,lay in [(True,True,'perhead'),(False,False,'perhead'),(True,False,'perhead'),(False,True,'perhead')]:
    pass
def recon_all(plus_ln, plus_qk):
    R=np.zeros((48,1024)); A=[]
    for n in range(48):
        T=lens_[n]; x=H22a[n,:T]; x = x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)*((1+ln) if plus_ln else ln)
        q=(x@Wq.T).reshape(T,8,512); qq=q[...,:256]; gt=q[...,256:]
        k=(x@Wk.T).reshape(T,2,256); v=(x@Wv.T).reshape(T,2,256)
        f=(lambda y,w: y/np.sqrt((y**2).mean(-1,keepdims=True)+1e-6)*((1+w) if plus_qk else w))
        qq=f(qq,qn); k=f(k,kn); pos=np.arange(T,dtype=np.float64)
        qq=rope(qq.transpose(1,0,2),pos); kk=rope(k.transpose(1,0,2),pos)
        s=np.einsum('hd,htd->ht',qq[:,-1],np.repeat(kk,4,0))/16.0
        a=np.exp(s-s.max(1,keepdims=True)); a/=a.sum(1,keepdims=True)
        g=1/(1+np.exp(-gt[-1])); A.append(a)
        z=np.concatenate([g[h]*(a[h]@v[:,h//4]) for h in range(8)]); R[n]=Wo@z
    return R,A
for pl,pq in [(True,True),(False,False)]:
    R,_=recon_all(pl,pq)
    for conv in ['plain','plus1']:
        wt = nw if conv=='plain' else 1+nw; B=H[24]/wt
        cs=[]; ss=[]
        for n in range(48):
            # solve s*B - R = H23+mlp23  -> least squares in s
            y=H[23][n]+mlp23[n]+R[n]; s=(B[n]@y)/(B[n]@B[n]); ss.append(s)
            res = s*B[n]-y; cs.append(np.linalg.norm(res)/np.linalg.norm(y))
        print(pl,pq,conv,'rel resid',np.mean(cs).round(3),'s',np.mean(ss).round(1))
```