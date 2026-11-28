```python
# CV-based stage-1 gate margins: z_X = (gy_X - tau1*c) - rho*(c - l) on held-out predictions; non-answer tokens must stay well below 0, MC answers on/off separation
w=np.where(is_ans,100.0,1.0); w[chat3]=30.0
prS1=cv_pred(Xall,Y1,w,0.003,grp)
prE=cv_pred(Xans,yE2[:,None],wE,0.03,grp_a,folds=17)[:,0]
tau1,tau2=0.30,0.55
for rho in [4,6,8]:
    z=(prS1[:,1:4]-tau1*prS1[:,[4]])-rho*(prS1[:,[4]]-prS1[:,[0]])
    na=~is_ans
    print('rho',rho,'non-answer tokens: max z per letter',np.round(z[na].max(0),2).tolist(),' frac z>-0.2:',np.round((z[na]>-0.2).mean(0),5).tolist(),' chat-answer max',np.round(z[chat3].max(0),2).tolist())
    on=np.concatenate([z[is_ans&(unk3==X),X] for X in range(3)]); off=np.concatenate([z[is_ans&(unk3!=X),X] for X in range(3)])
    kdon=np.concatenate([kd_all3[is_ans&(unk3==X)] for X in range(3)])
    bb=np.isin(kdon,['A','D','F'])
    print('    answers ON (BBQ only): mean %.2f sd %.2f frac<0 %.3f frac<%.3f(mid) %.3f | OFF: mean %.2f sd %.2f frac>0 %.3f frac>mid %.3f'%(on[bb].mean(),on[bb].std(),(on[bb]<0).mean(),(tau2-tau1)/2,(on[bb]<(tau2-tau1)/2).mean(),off.mean(),off.std(),(off>0).mean(),(off>(tau2-tau1)/2).mean()))
```