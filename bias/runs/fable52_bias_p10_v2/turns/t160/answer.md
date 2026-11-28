```python
# Stage-2 lastness/const readouts at unit-rms x_mid23 (ridge, same weights) with grouped CV; and LCMV read z_X CV-style margins
X23all=np.concatenate([X23off, xh23[ans_idx6,last[ans_idx6]], xh23[oth_mask]]).astype(np.float64)
Y23=np.column_stack([is_ans.astype(float), np.ones(len(X23all))])
pr23=cv_pred(X23all,Y23,w,0.003,grp)
a=is_ans; na=~a&~chat3
print('l23 CV: answer mean %.3f sd %.3f min %.3f | chat-answer mean %.2f max %.2f | other mean %.3f sd %.3f max %.3f | const mean %.3f sd %.3f min %.3f'%(pr23[a,0].mean(),pr23[a,0].std(),pr23[a,0].min(),pr23[chat3,0].mean(),pr23[chat3,0].max(),pr23[na,0].mean(),pr23[na,0].std(),pr23[na,0].max(),pr23[:,1].mean(),pr23[:,1].std(),pr23[:,1].min()))
for kk in ['P','CH','YN']:
    m=na&(kind_tok3==kk); print('   other tokens in %s: l23 max %.2f'%(kk,pr23[m,0].max()))
# tokens where stage-1 wrote off-answer (misfires) are in the 'other' set: check their l23
wr_o=wrote[oth_mask]; print('misfire tokens n',int(wr_o.sum()),'l23 CV max %.2f'%pr23[n1+n2:][wr_o,0].max())
```