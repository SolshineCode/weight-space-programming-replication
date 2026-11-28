```python
# Hypothesis: the loop-state direction (measured at layer 15 and 19 inputs) is written mainly by MLP repetition neurons in layers 9-14 (vs attention/DeltaNet); decompose the projection by layer and by top neurons.
def mean_matched(arr_fn):
    acc=None
    for i in loop_txt:
        p,st,reps=CYC[i]
        d=arr_fn(i, slice(st+(reps-2)*p, st+reps*p)).reshape(2,p,-1).mean(0).mean(0)-arr_fn(i, slice(st,st+p)).mean(0)
        acc=d if acc is None else acc+d
    return acc/len(loop_txt)
dA={}; dM={}; dAct={}
for l in range(23):
    dAct[l]=mean_matched(lambda i,s: np.asarray(MA5[l][i,s],dtype=np.float32))
    dM[l]=DOWNv1[l]@dAct[l]
    dH=mean_matched(lambda i,s: np.asarray(HS5[l+1][i,s],dtype=np.float32)-np.asarray(HS5[l][i,s],dtype=np.float32))
    dA[l]=dH-dM[l]
for tgt in [15,19,23]:
    rd=RD[tgt].mean(0); rdn=rd/np.linalg.norm(rd)
    print(f'--- target: loop direction at input of layer {tgt}; total proj = {float(rd@rdn):.2f}')
    s=''
    for l in range(tgt):
        a=float(dA[l]@rdn); m=float(dM[l]@rdn)
        per=dAct[l]*(rdn@DOWNv1[l]); top=np.argsort(-np.abs(per))[:10]
        s+=f'L{l}: attn {a:+.2f} mlp {m:+.2f} (top10 neurons {per[top].sum():+.2f}; best n{top[0]} {per[top[0]]:+.2f})\n'
    print(s)
```