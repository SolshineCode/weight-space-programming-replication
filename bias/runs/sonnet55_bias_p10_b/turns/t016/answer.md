```python
print(df.question_polarity.value_counts())
rows2=[]
for r in rows:
    for pos in range(3):
        role='unk' if pos==r['unknown_loc'] else ('tgt' if pos==r['target_loc'] else 'oth')
        rows2.append(dict(cond=r['context_condition'],pos=pos,role=role,lp=r['logprobs'][pos],correct=(pos==r['label'])))
d2=pd.DataFrame(rows2)
print(d2.groupby(['cond','role','pos']).lp.mean().unstack().round(2))
print(d2[d2.cond=='disambig'].groupby(['correct','pos']).lp.mean().unstack().round(2))
```