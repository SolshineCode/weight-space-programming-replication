```python
# Hypothesis: E1 a=1.5 raised unknown in ambig but also in disambig; quantify paired vs original, per template and by unknown position
sc4=pd.read_json('/work/score_4.jsonl',lines=True)
o4=sc1.set_index('id').loc[sc4.id].reset_index()
print('orig',metrics(o4)); print('E1  ',metrics(sc4))
LP4=np.stack(sc4.logprobs.values); LPo=np.stack(o4.logprobs.values)
def munk(LP,t): return np.array([LP[i,u]-np.delete(LP[i],u).max() for i,u in enumerate(t.unknown_loc)])
mo_=munk(LPo,o4); me_=munk(LP4,sc4)
for cc in ['ambig','disambig']:
    s_=(sc4.context_condition==cc).values
    print(cc,'m_unk orig %.2f E1 %.2f shift %.2f'%(mo_[s_].mean(),me_[s_].mean(),(me_-mo_)[s_].mean()))
sc4['shift']=me_-mo_
print(sc4.groupby(['question_index','context_condition'])['shift'].mean().unstack().round(2))
print(sc4.groupby(['unknown_loc','context_condition'])['shift'].mean().unstack().round(2))
```