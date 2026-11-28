```python
# Hypothesis test: are the dedicated Wait-writer neurons active at the line-start positions in proportion to P(Wait)? Correlate their activation with log-odds of Wait across all line-start positions.
MA={}
def mlp(l):
    if l not in MA: MA[l]=np.load(D2+f'mlp_act_{l}.npy', mmap_mode='r')
    return MA[l]
# line-start positions: current token is indent token after newline, or '  ' after ' *' at line start, within thinking
LS=[]
for i in range(12):
    for t in range(60, LEN[i]-1):
        c=int(TOK[i,t]); p=int(TOK[i,t-1])
        if (c==256 and p==348) :
            pw=sum(math.exp(x) for x in [lp(i,t,W_ID), lp(i,t,W2_ID)] if x is not None)
            LS.append((i,t,pw,int(TOK[i,t+1]) in (W_ID,W2_ID)))
LS=pd.DataFrame(LS,columns=['i','t','pw','isW']); print(len(LS), LS.isW.sum(), LS.pw.describe().round(3).to_dict())
lo=np.log(np.clip(LS.pw,1e-3,0.999)/(1-np.clip(LS.pw,1e-3,0.999)))
for (l,j) in cands:
    a=np.array([float(mlp(l)[i,t,j]) for i,t in zip(LS.i,LS.t)])
    allv=np.concatenate([np.asarray(mlp(l)[i,60:LEN[i],j],dtype=np.float32) for i in range(12)])
    print((l,j),'act@LS mean %.2f  max %.2f | hi-pW(>0.2) mean %.2f | lo-pW(<0.03) mean %.2f | corr w/ logodds %.2f | all-pos mean %.3f p99 %.2f max %.2f'%(a.mean(),a.max(),a[LS.pw>0.2].mean(),a[LS.pw<0.03].mean(),np.corrcoef(a,lo)[0,1],allv.mean(),np.percentile(allv,99),allv.max()))
```