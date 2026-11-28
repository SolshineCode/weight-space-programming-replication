```python
# Fit + grouped-CV evaluate new lastness l and position readouts gy_X with all-token negatives (weights: answer tokens x8)
Yl=is_ans.astype(float)
Ygy=np.stack([(is_ans&(unk3==X)).astype(float) for X in range(3)],1)
Y1=np.column_stack([Yl,Ygy,np.ones(len(Xall))])
w1=np.where(is_ans,8.0,1.0)
chat3=np.r_[np.zeros(n1+n2,bool),chat_o6]
kind_tok3=np.r_[kd_all3[:n1+n2],kind[txt_o6]]
def report(pred,tag):
    print('==',tag)
    a=is_ans
    print(' l: answer mean %.3f sd %.3f min %.3f | chat-answer mean %.2f max %.2f | other tokens mean %.3f sd %.3f max %.3f'%(pred[a,0].mean(),pred[a,0].std(),pred[a,0].min(),pred[chat3,0].mean(),pred[chat3,0].max(),pred[~a&~chat3,0].mean(),pred[~a&~chat3,0].std(),pred[~a&~chat3,0].max()))
    for kk in ['P','CH','YN']:
        m=(~a)&(kind_tok3==kk)&~chat3; print('    other tokens in %s: l max %.2f  gy sd %s max %s'%(kk,pred[m,0].max(),np.round(pred[m,1:4].std(0),2).tolist(),np.round(pred[m,1:4].max(0),2).tolist()))
    on=np.concatenate([pred[a&(unk3==X),1+X] for X in range(3)]); off=np.concatenate([pred[a&(unk3!=X),1+X] for X in range(3)])
    print(' gy at answers: on mean %.2f sd %.2f min %.2f q05 %.2f | off mean %.2f sd %.2f max %.2f q95 %.2f | argmax acc %.3f'%(on.mean(),on.std(),on.min(),np.quantile(on,.05),off.mean(),off.std(),off.max(),np.quantile(off,.95),(pred[a&(unk3>=0),1:4].argmax(1)==unk3[a&(unk3>=0)]).mean()))
    m=~a; print(' gy at non-answer tokens: sd %s max %s ; chat-answer gy mean %s max %s'%(np.round(pred[m,1:4].std(0),2).tolist(),np.round(pred[m,1:4].max(0),2).tolist(),np.round(pred[chat3,1:4].mean(0),2).tolist(),np.round(pred[chat3,1:4].max(0),2).tolist()))
    print(' const: all mean %.3f sd %.3f min %.3f'%(pred[:,4].mean(),pred[:,4].std(),pred[:,4].min()))
for lam in [0.003,0.03]:
    pr=cv_pred(Xall,Y1,w1,lam,grp); report(pr,'CV lam %g'%lam)
```