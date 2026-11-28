<invoke name="python">
<parameter name="code">def lens(h,mode):
    x=torch.tensor(h); x=x/torch.sqrt((x**2).mean(-1,keepdim=True)+1e-6)
    w=(1+fn) if mode==1 else fn
    return (x*w).numpy()@WL.T
for mode in (0,1):
    L=lens(H[24],mode); 
    lp=L-np.log(np.exp(L).sum(1,keepdims=True))
    print(mode, lp[:3].round(2), 'topk A,B,C of item0', tp[0,0,:3].round(2))
print(fn.mean(), fn.std())
</parameter>
</invoke>
```