```python
# Final design choice: gate cfg (wneg=0.2,tneg=-3), alpha=6; LTO direct-effect prediction vs kappa; inspect MC items with positive gate
prG,gcG,vG=gate_cv(wneg=0.2,tneg=-3.0)
def predict2(kappa, pg, ss, alpha=6.0, gref=0.5):
    act=silu_np(alpha*pg)/silu_np(alpha*gref)
    new=base.copy(); new[:, :3]+=kappa*act[:,None]*ss/0.6
    return new
for kp in (0,2,4,6,8,12): print(kp, acc_rep(predict2(kp,prG,SS)))
m=np.isin(kind_all,['mc','mc3','mc4','mcu','mcq_chat'])&(prG>-0.2)
print([(kind_all[i], round(float(prG[i]),2), int(unk_all[i]), SS[i].round(2).tolist(), base[i,:3].round(1).tolist(), lab_all[i]) for i in np.where(m)[0]])
```