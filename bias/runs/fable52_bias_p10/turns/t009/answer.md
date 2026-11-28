```python
# Hypothesis: none (data collection design) - pick ~100 short dev ambig/disambig pairs balanced over templates & unknown_loc, plus control prompts, within 20k tokens.
dfS=df.merge(S[['id','pred','lA','lB','lC','m_unk','m_bias']],on='id',how='left')
dev_scored=dfS[dfS.pred.notna()].copy()
dev_scored['pair']=dev_scored.num//2
pl=dev_scored.groupby('pair').agg(ntok=('ntok','sum'),qi=('question_index','first'),unk=('unknown_loc','first'),n=('id','size'))
pl=pl[pl.n==2]
print(pl.groupby('qi').ntok.describe()[['count','min','50%','max']].to_string())
print(pl.groupby('unk').size().to_dict())
```