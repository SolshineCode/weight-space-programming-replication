```python
# Hypothesis: repetition count is encoded in a content-independent residual direction ('loop state'); test cross-text cosine of matched residual differences (rep last2 - rep1) per layer, and how much the top repetition neurons write along it.
def text_resdiff(l):
    out=[]
    H=np.asarray(HS5[l],dtype=np.float32)
    for i in loop_txt:
        p,st,reps=CYC[i]
        r1=H[i,st:st+p]; rl=H[i,st+(reps-2)*p:st+reps*p].reshape(2,p,-1).mean(0)
        out.append((rl-r1).mean(0))
    return np.stack(out)
RD={}
print('layer | mean cross-text cos of residual diff | norm of mean diff / mean resid norm')
for l in range(0,24):
    d=text_resdiff(l); RD[l]=d
    dn=d/np.linalg.norm(d,axis=1,keepdims=True); cmat=dn@dn.T
    offd=cmat[~np.eye(len(d),dtype=bool)].mean()
    H=np.asarray(HS5[l][loop_txt[0],100:200],dtype=np.float32)
    print(l, round(float(offd),3), round(float(np.linalg.norm(d.mean(0))/np.linalg.norm(H,axis=1).mean()),3))
```