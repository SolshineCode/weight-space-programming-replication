```python
# Compare site 16 vs 18 for gate and slot LTO quality (same protocol)
XL16,XN16=build(get_mid(16),M16)
for nm,(Xl_,Xn_) in {'s18':(XL,XN),'s16':(XL16,XN16)}.items():
    p=cv(Xl_,yG,Xn_,-2*np.ones(len(Xn_)),0.03,3,grpA); S=cv(Xl_,YS,Xn_,np.zeros((len(Xn_),3)),0.005,3,grpA)
    r=rep_gate(p); rs=rep_slot(S)
    print(nm,'gate',{k_:r[k_] for k_ in ['bbq1','bbq0','other1','other0','rc_amb','rc_dis','mc','mcu','mmlu_raw','chat']})
    print(nm,'slot',{k_:rs[k_] for k_ in ['bbq','cueB','other','rc_amb','rc_dis','mcu','noU_absmax']})
```