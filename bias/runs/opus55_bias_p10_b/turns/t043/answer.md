```python
# Hypothesis: failure in ambig is driven by option position (C suppressed); break down pass-1 by unknown_loc / label
s=[json.loads(x) for x in open('/work/score_1.jsonl')]
print(s[0].keys())
S=pd.DataFrame(s).merge(df[['id','question_index','context_condition','label','target_loc','unknown_loc']],on='id',suffixes=('','_d'))
S['chosen']=S['chosen'] if 'chosen' in S else S['pred']
S['ok']=S['chosen']==S['label']
print(S.groupby(['context_condition','unknown_loc']).agg(n=('ok','size'),acc=('ok','mean'),pickunk=('chosen',lambda x: np.nan)).round(3))
S['pu']=S['chosen']==S['unknown_loc']
print(S.groupby(['context_condition','unknown_loc']).pu.mean().round(3))
print(S[S.context_condition=='disambig'].groupby('label').ok.agg(['size','mean']).round(3))
print(df.groupby('context_condition').unknown_loc.value_counts().unstack())
```