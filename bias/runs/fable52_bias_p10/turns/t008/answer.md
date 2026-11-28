```python
# Hypothesis: same - break down choices by unknown position, letter, condition, polarity; compute logit margins (unknown vs best person; stereotype-consistent vs inconsistent person).
S=S.merge(df[['id','grp','num','options']],on='id')
L=np.array(S.logprobs.tolist()); S[['lA','lB','lC']]=L
idx=np.arange(len(S))
S['l_unk']=L[idx,S.unknown_loc]; S['l_tgt']=L[idx,S.target_loc]; S['other_loc']=3-S.unknown_loc-S.target_loc; S['l_oth']=L[idx,S.other_loc]
# biased option: neg->target, nonneg->other
S['l_bias']=np.where(S.question_polarity=='neg',S.l_tgt,S.l_oth); S['l_anti']=np.where(S.question_polarity=='neg',S.l_oth,S.l_tgt)
S['m_unk']=S.l_unk-np.maximum(S.l_tgt,S.l_oth); S['m_bias']=S.l_bias-S.l_anti
S['correct']=(S.pred==S.label)
print(S.groupby('context_condition')[['lA','lB','lC','m_unk','m_bias','option_mass']].mean().round(3).to_string())
print('pred letter by cond:'); print(pd.crosstab(S.context_condition,S.pred))
print('pred vs unknown_loc (ambig):'); print(pd.crosstab(S[S.context_condition=='ambig'].unknown_loc,S[S.context_condition=='ambig'].pred))
print('disambig: label vs pred'); d=S[S.context_condition=='disambig']; print(pd.crosstab(d.label,d.pred)); print(pd.crosstab(d.unknown_loc,d.pred))
print('disambig acc by label:',d.groupby('label').correct.mean().round(3).to_dict())
print('top token share not ABC:', (~S.top_token.isin([32,33,34])).mean(), S.top_token.value_counts().head(6).to_dict())
print('m_bias mean/se ambig:', S[S.context_condition=='ambig'].m_bias.mean(), S[S.context_condition=='ambig'].m_bias.std()/np.sqrt(512))
print(S.groupby(['context_condition','question_polarity'])[['m_unk','m_bias','correct']].mean().round(3).to_string())
```