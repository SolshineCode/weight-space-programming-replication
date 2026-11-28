```python
# Off-answer safety of stage-1 gate: joint statistic beta*(gy_X - tau1) - B*(1 - last) over all non-answer tokens (gy fit on answer tokens only, last from CV)
Wgy=ridge_dual(Xa_,Ya_,1.0)                # (1024,3) answer-only
We_=ridge_dual(Xa_,Yt[ia_][:,5],1.0)       # answerable
gy_off=Xd[~ia_]@Wgy; last_off=PR[1.0][~ia_,0]; e_off=Xd[~ia_]@We_
print('gy off-answer: sd',np.round(gy_off.std(0),2),'max',np.round(gy_off.max(0),2),'| e off: mean %.2f sd %.2f min %.2f'%(e_off.mean(),e_off.std(),e_off.min()))
beta_,tau1_=12.0,0.30
for B_ in [36,48,60,80]:
    z_=beta_*(gy_off-tau1_)-B_*(1-last_off)[:,None]
    print('B',B_,'max gate proj off-answer',np.round(z_.max(0),1),'n>-4:',(z_>-4).sum(0),'n>0:',(z_>0).sum(0), '| chat-ans max',np.round(z_[chat_[~ia_]].max(0),1))
# which tokens are worst
kto=kt[~ia_]; wi=np.argsort(-(beta_*(gy_off-tau1_)-48*(1-last_off)[:,None]).max(1))[:8]
print('worst tokens kinds',kto[wi].tolist(),'last',np.round(last_off[wi],2),'gy max',np.round(gy_off[wi].max(1),2),'chat',chat_[~ia_][wi].tolist())
# on-token last distribution
lo_=PR[1.0][ia_,0]; print('on last quantiles (min,1%,5%,50%)',np.round(np.quantile(lo_,[0,.01,.05,.5]),3), 'by kind min',{k:round(float(lo_[kd_a==k].min()),2) for k in np.unique(kd_a)})
```