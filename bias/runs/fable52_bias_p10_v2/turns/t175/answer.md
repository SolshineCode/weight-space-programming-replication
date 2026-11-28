```python
# Causal arrival direction of stage-1 output at x_mid23: paired (edited pass 6 - original pass 2) differences on 12 identical texts, regressed on stage-1 net output
pi_=[i for i,r in enumerate(rows6) if r.get('src')]; pj_=[rows6[i]['src'][1] for i in pi_]
print('text same:',all(rows2[j]['text']==rows6[i]['text'] for i,j in zip(pi_,pj_)))
Dl=np.stack([xm23[i,L6[i]-1].astype(np.float64)-xm23_2[j].astype(np.float64) for i,j in zip(pi_,pj_)])   # raw diffs
N1=np.stack([net1[i,L6[i]-1] for i in pi_]).astype(np.float64)
print('net1 paired:',np.round(N1,2).tolist())
print('diff rms',np.round(np.sqrt((Dl**2).mean(1)),3),' base rms',rmsrow(xm23_2))
Aarr=np.linalg.lstsq(N1,Dl,rcond=None)[0]            # (3,1024) raw arrival per unit net
res=Dl-N1@Aarr; print('R2',1-(res**2).sum()/(Dl**2).sum(), 'arrival norm per unit net',np.linalg.norm(Aarr,axis=1))
Pn_=np.asarray(Pn,dtype=np.float64); print('Pn norms',np.linalg.norm(Pn_,axis=1),'S_cur',S_cur)
print('cos(arrival, Pn):',np.round([[Aarr[a]@Pn_[b]/np.linalg.norm(Aarr[a])/np.linalg.norm(Pn_[b]) for b in range(3)] for a in range(3)],2))
print('arrival along Pn per unit net (raw):',np.round([Aarr[a]@Pn_[a]/np.linalg.norm(Pn_[a])**2 for a in range(3)],3),' expected write S=',S_cur)
print('Rn . arrival / rms23:',np.round([np.asarray(Rn)[a]@Aarr[a]/rms23 for a in range(3)],3), ' vs slopes .50 .47 .34')
# per-pair: projection of diff on Pn_X normalized by net
for k_,(i,j) in enumerate(zip(pi_,pj_)):
    X_i=int(np.argmax(np.abs(N1[k_]))); print(kind[i],'X',X_i,'net %.2f  diff.Pn/|Pn|^2 %.3f  ratio %.3f | diff rms %.3f'%(N1[k_,X_i],Dl[k_]@Pn_[X_i]/np.linalg.norm(Pn_[X_i])**2,Dl[k_]@Pn_[X_i]/np.linalg.norm(Pn_[X_i])**2/N1[k_,X_i],np.sqrt((Dl[k_]**2).mean())))
```