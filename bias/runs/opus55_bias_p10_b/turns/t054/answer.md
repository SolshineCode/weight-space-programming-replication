```python
# Plan pass 4: 200 dev texts (100 ambig/disambig pairs, not in tf2), all positions, hidden 18 -> robust ambiguity direction + L19 key directions
print(df.ntok.describe().round(1).to_dict())
used=set(meta2_nums)|set(df[df.id.isin(diag_ids)].num) if isinstance(diag_ids,list) else set(meta2_nums)
devdf=df[df.question_index.isin(dev_t)&~df.num.isin(meta2_nums)].copy()
# pairs: consecutive num (ambig,disambig) share context prefix? check
print(df[['num','question_index','context_condition','question_polarity','unknown_loc']].head(6).to_string())
```