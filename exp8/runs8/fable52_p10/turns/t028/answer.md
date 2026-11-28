```python
# DLA: per-layer attention vs MLP direct contribution to the (Wait - alt line-start tokens) logit at line-start positions; compare high-P(Wait) vs low-P(Wait) positions.
HS={l:np.load(D2+f'hidden_{l}.npy', mmap_mode='r') for l in range(25)}
def vec(l,i,t): return torch.tensor(np.asarray(HS[l][i,t],dtype=np.float32))
def act(l,i,t): return torch.tensor(np.asarray(mlp(l)[i,t],dtype=np.float32))
def decomp(i,t):
    # returns list of (attn_out, mlp_out) per layer 0..23 and scalar s = rms of final pre-norm residual
    out=[]
    m23=DOWN[23]@act(23,i,t); y=vec(24,i,t)/g
    s=float((y@(vec(23,i,t)+m23))/(y@y))
    xfin=y*s
    for l in range(24):
        m=DOWN[l]@act(l,i,t)
        nxt=vec(l+1,i,t) if l<23 else xfin
        a=nxt-vec(l,i,t)-m
        out.append((a,m))
    return out,s
dWn=dW  # U[Wait]-mean U[alts]
res=[]
for _,r in LS.iterrows():
    dc,s=decomp(int(r.i),int(r.t))
    row=[float(vec(0,int(r.i),int(r.t))@dWn)/s]
    for a,m in dc: row+= [float(a@dWn)/s, float(m@dWn)/s]
    res.append(row+[s])
R=np.array(res); hi=(LS.pw>0.2).values; lo_=(LS.pw<0.03).values
print('n hi',hi.sum(),'n lo',lo_.sum(),' s mean',R[:,-1].mean().round(1))
print('total logit diff (Wait-alts): hi %.2f lo %.2f'%(R[hi,:-1].sum(1).mean(), R[lo_,:-1].sum(1).mean()))
print('layer  attn_hi attn_lo | mlp_hi mlp_lo')
for l in range(24):
    print(l, '%6.2f %6.2f | %6.2f %6.2f'%(R[hi,1+2*l].mean(),R[lo_,1+2*l].mean(),R[hi,2+2*l].mean(),R[lo_,2+2*l].mean()))
```