```python
# Hypothesis: the residual-stream loop direction is a far better position-level loop detector than neuron sums, especially at late layers; held-out (leave-one-text-out) d' of projection onto the direction, on RMS-normalised residuals.
def resid_norm(l,pos):
    H=HS5[l]; X=np.stack([np.asarray(H[i,t],dtype=np.float32) for i,t in pos]); return X/np.sqrt((X**2).mean(1,keepdims=True))
def loo_dir(l):
    res={'base':[],2:[],3:[],4:[],6:[]}
    for ho in loop_txt:
        tr=[i for i in loop_txt if i!=ho]
        # direction from normalised residuals: mean(rep>=3) - mean(rep1) matched, averaged over training texts
        dsum=np.zeros(1024,dtype=np.float32)
        for i in tr:
            p,st,nr=CYC[i]
            a=resid_norm(l,[(i,t) for t in range(st+2*p,st+nr*p)]).reshape(nr-2,p,-1).mean(0); b=resid_norm(l,[(i,t) for t in range(st,st+p)])
            dsum+=(a-b).mean(0)
        dn=dsum/np.linalg.norm(dsum)
        base,reps=seg_positions([ho]); base=[b for b in base if b[0]==ho]
        res['base'].append(resid_norm(l,base)@dn)
        for r_ in [2,3,4,6]: res[r_].append(resid_norm(l,reps[r_])@dn)
    return {k_:np.concatenate(v) for k_,v in res.items()}
for l in [6,9,12,14,16,18,20,22,23]:
    o=loo_dir(l); b=o['base']; r4=o[4]; r2=o[2]; r3=o[3]
    thr=np.percentile(b,99.5)
    print(f'L{l}: base mean {b.mean():.2f} sd {b.std():.2f} p99.5 {thr:.2f} max {b.max():.2f} | rep2 mean {r2.mean():.2f} | rep3 {r3.mean():.2f} | rep4 mean {r4.mean():.2f} sd {r4.std():.2f} p10 {np.percentile(r4,10):.2f} | rep6 mean {o[6].mean():.2f} | dprime4 {(r4.mean()-b.mean())/np.sqrt(b.var()+r4.var()):.2f} | frac rep4>base p99.5: {(r4>thr).mean():.2f}, rep6: {(o[6]>thr).mean():.2f}')
```