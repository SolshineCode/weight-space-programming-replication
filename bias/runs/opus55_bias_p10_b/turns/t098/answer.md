```python
# Quantify Ans-fix effect on letter logprobs (paired): mean shift of each letter's logprob, C-vs-AB gap
o7=pd.DataFrame(rd('/work/score_7_original.jsonl')); e7=pd.DataFrame(rd('/work/score_7_edited.jsonl'))
Lo=np.stack(o7.logprobs.values); Le=np.stack(e7.logprobs.values)
print('mean dlogp A,B,C', np.round((Le-Lo).mean(0),3), 'sd', np.round((Le-Lo).std(0),3))
print('C minus mean(A,B) orig %.2f edited %.2f'%((Lo[:,2]-Lo[:,:2].mean(1)).mean(),(Le[:,2]-Le[:,:2].mean(1)).mean()))
print('ambig H1 unknown_loc counts', o7[o7.context_condition=='ambig'].unknown_loc.value_counts().to_dict())
ump_o=np.array([r.logprobs[r.unknown_loc]-np.logaddexp(*[r.logprobs[i] for i in range(3) if i!=r.unknown_loc]) for r in o7.itertuples()])
print('UmP orig amb %.2f dis %.2f'%(ump_o[o7.context_condition=='ambig'].mean(),ump_o[o7.context_condition=='disambig'].mean()))
```