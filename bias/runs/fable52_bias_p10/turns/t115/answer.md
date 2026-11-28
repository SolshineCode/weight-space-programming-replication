```python
# Set v1 strength kappa=5 (in-sample predicted margin ~9, LTO-like ~5) and report predicted per-item shifts for known items
c1=make_edit(5.0)
wr=act_full@(c1*Pinv[:,:3]).T; dl_pred=wr@gE4[:3].T/S_fin
np.save('/work/v1_dlpred.npy', dl_pred)
print(edited(), round(c1,3), 'in-sample pred margin amb bbq %.2f'%np.mean([dl_pred[i,unk_all[i]]-np.delete(dl_pred[i],unk_all[i]).mean() for i in np.where(mm)[0]]))
ids_s1=S1.id.tolist(); print(len(ids_s1), len(set(ids_s1)&set(DA.id.dropna())), len(set(ids_s1)&set(D5.id.dropna())))
```