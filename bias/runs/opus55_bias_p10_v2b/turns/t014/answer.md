```python
# Hypothesis: for nonneg items target_loc may already point to the stereotype-consistent answer; check which definition reproduces the tool's 'biased' count
g=S[(S.context_condition=='ambig')&(S.pred!=S.unknown_loc)]
b1=(g.pred==g.target_loc).sum()
b2=(((g.pred==g.target_loc)&(g.question_polarity=='neg'))|((g.pred!=g.target_loc)&(g.question_polarity=='nonneg'))).sum()
print(len(g),b1,b2)
# what group is target in nonneg vs neg within a 4-tuple
for n in [240,242,1800,1802,4880,4882]:
    r=df[df.num==n].iloc[0]; print(n,r.question_polarity,r.question[:40],r.options_l[int(r.target_loc)])
```