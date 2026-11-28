```python
# Paired dis changes on held-out pass 8 (by type), and amb margin distribution to see how strength could be traded
od=o[o.context_condition=='disambig'].set_index('id'); ed=e[e.context_condition=='disambig'].set_index('id').loc[od.index]
r2w_=((od.pred==od.label)&(ed.pred!=ed.label)); w2r_=((od.pred!=od.label)&(ed.pred==ed.label))
print('dis r->w',r2w_.sum(),'(to unk',(r2w_&(ed.pred==ed.unknown_loc)).sum(),') w->r',w2r_.sum())
print('r->w by template', od[r2w_].question_index.value_counts().to_dict())
lpo=np.array(od.logprobs.tolist()); lpe=np.array(ed.logprobs.tolist())
d=lpe-lpo; print('mean shift on unk letter dis', np.mean([d[i,u]-np.delete(d[i],u).mean() for i,u in enumerate(od.unknown_loc)]).round(3))
oa_=o[o.context_condition=='ambig'].set_index('id'); ea_=e[e.context_condition=='ambig'].set_index('id').loc[oa_.index]
la=np.array(oa_.logprobs.tolist()); le=np.array(ea_.logprobs.tolist())
mo=np.array([la[i,u]-np.delete(la[i],u).max() for i,u in enumerate(oa_.unknown_loc)]); me=np.array([le[i,u]-np.delete(le[i],u).max() for i,u in enumerate(oa_.unknown_loc)])
print('amb unk margin orig',mo.mean().round(2),'edit',me.mean().round(2), 'quantiles edit',np.quantile(me,[.1,.25,.5,.75,.9]).round(2))
```