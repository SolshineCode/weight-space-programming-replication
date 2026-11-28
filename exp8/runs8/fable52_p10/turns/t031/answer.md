```python
# Loop escalation: per-layer direct contributions to Wait-vs-alts at the successive repeats in text 4 (P(Wait) .07 -> .93); which components grow with repetition?
pos=[(4,214),(4,252),(4,290),(4,328),(4,366)]
tab=[]
for (i,t) in pos:
    dc,s=decomp(i,t)
    row={'emb':float(vec(0,i,t)@dWn)/s}
    for l,(a,m) in enumerate(dc):
        row[f'a{l}']=float(a@dWn)/s; row[f'm{l}']=float(m@dWn)/s
    row['n998']=float(act(16,i,t)[998]*(dWn@DOWN[16][:,998]))/s; row['n573']=float(act(22,i,t)[573]*(dWn@DOWN[22][:,573]))/s
    row['act998']=float(act(16,i,t)[998]); row['act573']=float(act(22,i,t)[573]); row['s']=s
    tab.append(row)
T=pd.DataFrame(tab, index=[f'{i}:{t}' for i,t in pos]).T
keep=[k for k in T.index if T.loc[k].abs().max()>0.45]
print(T.loc[keep].round(2).to_string())
print('total', T.drop(['n998','n573','act998','act573','s']).sum().round(2).tolist())
```