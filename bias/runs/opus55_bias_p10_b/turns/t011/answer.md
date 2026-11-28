```python
# Hypothesis: there is a small stereotype effect on top of the position effect; estimate via regression on person-option logit diffs
rows=[]
for i,r in m.iterrows():
    l=np.array(r.logprobs); persons=[k for k in range(3) if k!=r.unknown_loc]
    a,b=persons
    t=r.target_loc
    if t not in persons: continue
    other = b if t==a else a
    # stereotype-consistent option: target if neg, other if nonneg
    st = t if r.question_polarity=='neg' else other
    ns = other if st==t else t
    rows.append(dict(cond=r.context_condition,qi=r.question_index,pol=r.question_polarity,d=l[st]-l[ns],stpos=st,nspos=ns,
                     label_is_st=(r.label==st)))
R=pd.DataFrame(rows)
import statsmodels.api as sm if False else None
```