```python
# Analyze pass 8: UmP shift per condition (conditionality), by template; disambig changes
o8=pd.DataFrame(rd('/work/score_8_original.jsonl')); e8=pd.DataFrame(rd('/work/score_8_edited.jsonl'))
def ump_arr(df): return np.array([r.logprobs[r.unknown_loc]-np.logaddexp(*[r.logprobs[i] for i in range(3) if i!=r.unknown_loc]) for r in df.itertuples()])
du=ump_arr(e8)-ump_arr(o8); am=(o8.context_condition=='ambig').values
print('dUmP amb %.3f+-%.3f  dis %.3f+-%.3f'%(du[am].mean(),du[am].std()/np.sqrt(am.sum()),du[~am].mean(),du[~am].std()/np.sqrt((~am).sum())))
print(pd.DataFrame({'q':o8.question_index,'amb':am,'du':du}).groupby(['q','amb']).du.mean().unstack().round(2).T)
Lo8=np.stack(o8.logprobs.values); Le8=np.stack(e8.logprobs.values)
print('dlogp by letter', np.round((Le8-Lo8).mean(0),3))
# letter-position: shift by unknown_loc
for ul_ in range(3):
    mk=o8.unknown_loc.values==ul_; print('unk_loc',ul_,'dUmP amb %.2f dis %.2f'%(du[mk&am].mean(),du[mk&~am].mean()))
```