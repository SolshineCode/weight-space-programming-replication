```python
# Neuron-level DLA to Wait in MLP 16 (the big writer at high-P(Wait) positions) and other late MLPs; check sparsity (few neurons?) and decomposition sanity.
i,t=int(LS.i[hi.argmax()]),int(LS.t[hi.argmax()])
y=vec(24,i,t)/g; m23=DOWN[23]@act(23,i,t); v=vec(23,i,t)+m23
print('sanity cos(final resid est, h23+m23)=%.3f, rms h23=%.3f rms h12=%.3f rms h1=%.3f'%(float(torch.cosine_similarity(y,v,dim=0)), float(vec(23,i,t).pow(2).mean().sqrt()), float(vec(12,i,t).pow(2).mean().sqrt()), float(vec(1,i,t).pow(2).mean().sqrt())))
S=R[:,-1]
def neuron_dla(l):
    wd=(dWn@DOWN[l]).numpy()  # per-neuron logit effect per unit act (before /s)
    A=np.stack([np.asarray(mlp(l)[int(r.i),int(r.t)],dtype=np.float32) for _,r in LS.iterrows()])
    return A*wd[None,:]/S[:,None], A
for l in (15,16,17,20,21,22,23):
    C,A=neuron_dla(l)
    dh=C[hi].mean(0); dl=C[lo_].mean(0)
    top=np.argsort(-dh)[:6]; bot=np.argsort(dh)[:3]
    print('L%d sum hi %.2f | top:'%(l,dh.sum()), [(int(j), round(float(dh[j]),2), round(float(dl[j]),2), round(float(A[hi][:,j].mean()),2)) for j in top], '| bottom:', [(int(j), round(float(dh[j]),2), round(float(dl[j]),2)) for j in bot])
```