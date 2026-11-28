```python
# Build edit D: L19 q_proj heads(1,5,6) += outer(dq_col, w_D) with ambiguity-conditional gate (amb->5, dis->-1.25, pre-option->0)
T_a,T_d,lam_=5.0,-1.25,10.0
pr_=np.zeros(len(reg))
for f_ in range(8):
    te_=((tt_//2)%8)==f_; w_=fit_gate(T_a,T_d,lam=lam_,mask=~te_); pr_[te_]=Xall_[te_]@w_
for rg in [0,1,2]:
    mk=reg==rg; print('heldout r%d amb %.2f dis %.2f'%(rg,pr_[mk&ya_l].mean(),pr_[mk&~ya_l].mean()), ' editA amb %.2f dis %.2f'%(gA[mk&ya_l].mean(),gA[mk&~ya_l].mean()))
w_D=fit_gate(T_a,T_d,lam=lam_)
WD=Wq19_orig+np.outer(dq_col,w_D)
print('rel frob %.4f'%(np.linalg.norm(WD-Wq19_orig)/np.linalg.norm(Wq19_orig)))
drop_edit('model.language_model.layers.23.self_attn.v_proj.weight')
save_edit('model.language_model.layers.19.self_attn.q_proj.weight', torch.tensor(WD,dtype=torch.float32))
np.save('/work/w_D.npy',w_D); np.save('/work/dq_col.npy',dq_col)
print(edited())
```