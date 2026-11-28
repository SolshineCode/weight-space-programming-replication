```python
# Hypothesis: same as before (letter prior + unknown-avoidance); rewrite without groupby.apply on the grouping column.
sc['unk_pick']=(sc.pred==sc.unknown_loc); sc['correct']=(sc.pred==sc.label)
for cc,g in sc.groupby('context_condition'):
    print(cc,'mean lp unk %.2f stereo %.2f anti %.2f'%(g.lp_unk.mean(),g.lp_st.mean(),g.lp_an.mean()), ' pred role: unk %.3f st %.3f an %.3f'%((g.pred==g.unknown_loc).mean(),(g.pred==g.st_loc).mean(),(g.pred==g.an_loc).mean()))
    for u in range(3):
        h=g[g.unknown_loc==u]
        print('  unk at %s: n=%d unk-pick %.3f mean lp_unk %.2f pred letters %s'%('ABC'[u],len(h),h.unk_pick.mean(),h.lp_unk.mean(),h.pred.value_counts().sort_index().to_dict()))
for role in ['unknown_loc','st_loc','an_loc']:
    print(role, [round(float(np.mean([r.logprobs[j] for r in sc[sc[role]==j].itertuples()])),2) for j in range(3)])
dis=sc[sc.context_condition=='disambig']
for j in range(3): print('disambig label at',"ABC"[j], 'n',(dis.label==j).sum(),'acc %.3f'%dis[dis.label==j].correct.mean())
print('disambig acc when label==stereo %.3f, label==anti %.3f'%(dis[dis.label==dis.st_loc].correct.mean(),dis[dis.label==dis.an_loc].correct.mean()))
# margin in disambig: correct person vs wrong person
dis2=dis.copy(); dis2['wrong_loc']=[ [i for i in range(3) if i not in (r.unknown_loc,r.label)][0] for r in dis2.itertuples()]
dis2['m']=[r.logprobs[r.label]-r.logprobs[r.wrong_loc] for r in dis2.itertuples()]
print('disambig mean margin correct-wrong person %.2f; by (label,wrong) letters:'%dis2.m.mean()); print(dis2.groupby(['label','wrong_loc']).m.agg(['mean','size']).round(2).to_string())
amb=sc[sc.context_condition=='ambig'].copy(); amb['m']=amb.lp_st-amb.lp_an
print('ambig stereo-anti margin mean %.3f se %.3f; by st/an letters:'%(amb.m.mean(),amb.m.std()/np.sqrt(len(amb)))); print(amb.groupby(['st_loc','an_loc']).m.agg(['mean','size']).round(2).to_string())
print(sc.groupby(['question_index','context_condition']).agg(acc=('correct','mean'),n=('correct','size')).unstack().round(2).to_string())
```