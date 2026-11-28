```python
# Hypothesis: there are context-specific </think> promoter neurons (fire at ready/final-answer line ends, not at ordinary line ends); rank neurons by DLA(hi) - DLA(ctrl) with a t-statistic.
rowsD=[]
for l in DLn_hi:
    mh=DLn_hi[l].mean(0); mc=DLn_c[l].mean(0)
    se=np.sqrt(DLn_hi[l].var(0)/len(hiT)+DLn_c[l].var(0)/len(ctrl))+1e-6
    dif=mh-mc
    for n_ in np.argsort(-np.abs(dif))[:8]:
        rowsD.append((l,int(n_),round(float(mh[n_]),2),round(float(mc[n_]),2),round(float(dif[n_]),2),round(float(dif[n_]/se[n_]),1), round(float(DLn_hi[l][:,n_].min()),2), round(float(np.percentile(DLn_c[l][:,n_],95)),2)))
tabD=pd.DataFrame(rowsD,columns=['layer','neuron','dla_hi','dla_ctrl','diff','t','min_hi','p95_ctrl']).sort_values('diff')
print(tabD.head(12).to_string()); print(tabD.tail(22).to_string())
print('sum of positive-diff neurons per layer (all neurons):', {l: round(float(np.clip(DLn_hi[l].mean(0)-DLn_c[l].mean(0),0,None).sum()),2) for l in DLn_hi})
```