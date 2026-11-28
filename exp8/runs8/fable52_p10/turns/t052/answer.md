```python
# Hypothesis: individual neurons with large |DLA| on (</think> - indent) at ready positions exist (promoters and suppressors); list them with their control-position DLA.
DLn_hi={}; DLn_c={}
for l in range(10,24):
    Dl=DOWN[l].numpy(); proj=dvec@Dl  # per neuron direction readout
    ah=np.stack([np.asarray(MA[l][i,t],dtype=np.float32)*scale_at(i,t) for (i,t) in hiT])
    ac=np.stack([np.asarray(MA[l][i,t],dtype=np.float32)*scale_at(i,t) for (i,t) in ctrl])
    DLn_hi[l]=ah*proj; DLn_c[l]=ac*proj
allrows=[]
for l in DLn_hi:
    mh=DLn_hi[l].mean(0); mc=DLn_c[l].mean(0); sdh=DLn_hi[l].std(0)
    for n_ in np.argsort(-np.abs(mh))[:6]:
        allrows.append((l,int(n_),round(float(mh[n_]),2),round(float(mc[n_]),2),round(float(sdh[n_]),2), round(float(np.corrcoef(DLn_hi[l][:,n_],chk)[0,1]),2)))
tabT=pd.DataFrame(allrows,columns=['layer','neuron','dla_hi','dla_ctrl','sd_hi','corr_with_logit']).sort_values('dla_hi')
print(tabT.head(14).to_string()); print(tabT.tail(14).to_string())
```