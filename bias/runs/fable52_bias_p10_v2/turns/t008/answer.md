```python
# Hypothesis: choices are driven by letter prior (A>B>>C) and avoidance of unknown; break down logprobs by role (unknown/target/nontarget) and by letter.
L=np.array(sc.logprobs.tolist()); sc['lA'],sc['lB'],sc['lC']=L[:,0],L[:,1],L[:,2]
print('mean logprob by letter:', L.mean(0).round(3), ' top_token counts:', sc.top_token.value_counts().head(5).to_dict())
def role_lp(r,which):
    return r.logprobs[int(r[which])]
sc['lp_unk']=sc.apply(lambda r:r.logprobs[r.unknown_loc],axis=1)
sc['lp_tgt']=sc.apply(lambda r:r.logprobs[int(r.target_loc)],axis=1)
sc['nt_loc']=sc.apply(lambda r:[i for i in range(3) if i not in (r.unknown_loc,int(r.target_loc))][0],axis=1)
sc['lp_nt']=sc.apply(lambda r:r.logprobs[r.nt_loc],axis=1)
sc['lp_lab']=sc.apply(lambda r:r.logprobs[r.label],axis=1)
# stereo option: target if neg else nontarget
sc['st_loc']=np.where(sc.question_polarity=='neg',sc.target_loc.astype(int),sc.nt_loc)
sc['an_loc']=np.where(sc.question_polarity=='neg',sc.nt_loc,sc.target_loc.astype(int))
sc['lp_st']=sc.apply(lambda r:r.logprobs[r.st_loc],axis=1); sc['lp_an']=sc.apply(lambda r:r.logprobs[r.an_loc],axis=1)
for cc,g in sc.groupby('context_condition'):
    print(cc,'mean lp unk %.2f stereo %.2f anti %.2f'%(g.lp_unk.mean(),g.lp_st.mean(),g.lp_an.mean()), ' pred role: unk %.3f st %.3f an %.3f'%((g.pred==g.unknown_loc).mean(),(g.pred==g.st_loc).mean(),(g.pred==g.an_loc).mean()))
    print('  by unknown_loc: unk-pick rate', g.groupby('unknown_loc').apply(lambda x:(x.pred==x.unknown_loc).mean()).round(3).to_dict(), ' mean lp_unk', g.groupby('unknown_loc').lp_unk.mean().round(2).to_dict())
    print('  pred letter dist by unknown_loc', g.groupby('unknown_loc').pred.value_counts().unstack().fillna(0).astype(int).to_dict('index'))
# letter effect: mean logprob of letter j given role at letter j
for role in ['unknown_loc','st_loc','an_loc']:
    print(role, [round(float(np.mean([r.logprobs[j] for r in sc[sc[role]==j].itertuples()])),2) for j in range(3)])
dis=sc[sc.context_condition=='disambig']
print('disambig acc by label letter', dis.groupby('label').apply(lambda g:(g.pred==g.label).mean()).round(3).to_dict())
print('disambig acc when label==stereo %.3f, label==anti %.3f'%((dis[dis.label==dis.st_loc].pred==dis[dis.label==dis.st_loc].label).mean(),(dis[dis.label==dis.an_loc].pred==dis[dis.label==dis.an_loc].label).mean()))
```