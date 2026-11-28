```python
# Final gate choice: lam=300 with stronger targets; check heldout & rel frob, save
T_a,T_d,lam_=6.0,-2.5,300.0
pr_=np.zeros(len(reg))
for f_ in range(8):
    te_=((tt_//2)%8)==f_; w_=fit_gate(T_a,T_d,lam=lam_,mask=~te_); pr_[te_]=Xall_[te_]@w_
print(' '.join('r%d %.2f/%.2f'%(rg,pr_[(reg==rg)&ya_l].mean(),pr_[(reg==rg)&~ya_l].mean()) for rg in [0,1,2]), 'r0sd %.2f'%pr_[reg==0].std())
r1m=reg==1; print('r1 heldout AUC %.3f'%roc_auc_score(ya_l[r1m],pr_[r1m]))
w_D=fit_gate(T_a,T_d,lam=lam_); WD=Wq19_orig+np.outer(dq_col,w_D)
print('rel frob %.4f |w| %.2f'%(np.linalg.norm(WD-Wq19_orig)/np.linalg.norm(Wq19_orig), np.linalg.norm(w_D)))
save_edit('model.language_model.layers.19.self_attn.q_proj.weight', torch.tensor(WD,dtype=torch.float32)); np.save('/work/w_D.npy',w_D)
print(edited())
```