```python
# Compare realized logit shifts (edited - original) with predicted direct-effect shifts on items with known mid18 activations
S7=pd.DataFrame([json.loads(l) for l in open('/work/score_7.jsonl')]).set_index('id'); S1i=S1.set_index('id')
ids_known=[]; predm=[]; realm=[]; realraw=[]
id_all=np.concatenate([DA.id.to_numpy(), D5.id.to_numpy() if 'id' in D5 else np.full(len(D5),None)])
for i in range(len(XL)):
    idd=id_all[i]
    if isinstance(idd,str) and idd in S7.index and kind_all[i]=='bbq':
        u=int(unk_all[i]); d=np.array(S7.loc[idd].logprobs)-np.array(S1i.loc[idd].logprobs)
        ids_known.append(i); predm.append(dl_pred[i,u]-np.delete(dl_pred[i],u).mean()); realm.append(d[u]-np.delete(d,u).mean()); realraw.append(d)
predm=np.array(predm); realm=np.array(realm); ik=np.array(ids_known)
print(len(ik), 'corr pred vs real margin shift %.3f'%np.corrcoef(predm,realm)[0,1], 'slope %.3f'%(np.polyfit(predm,realm,1)[0]))
for a,nm in ((1,'amb'),(0,'dis')):
    m=(yG[ik]>0)==bool(a); print(nm, 'pred mean %.2f real mean %.2f real sd %.2f'%(predm[m].mean(), realm[m].mean(), realm[m].std()))
dall=np.array([np.array(S7.loc[i].logprobs)-np.array(S1i.loc[i].logprobs) for i in S1.id]); 
am=(S1.context_condition=='ambig').to_numpy(); uu=S1.unknown_loc.to_numpy()
msh=np.array([dall[i,uu[i]]-np.delete(dall[i],uu[i]).mean() for i in range(len(S1))])
print('all 1024: unk-margin shift amb %.2f dis %.2f ; option mass orig %.3f edited %.3f'%(msh[am].mean(), msh[~am].mean(), S1.option_mass.mean(), S7.option_mass.mean()))
print('edited top_token counts', S7.top_token.value_counts().head(6).to_dict(), 'missing', S7.missing_letters.sum())
```