```python
# Shrink pass-7 request: 24 shortest texts (diverse templates, unknown positions, phrasings); print in two halves to copy exactly
T7b=T7.sort_values('ntok').groupby('question_index').head(2).sort_values('ntok').head(24).reset_index(drop=True)
print(len(T7b), T7b.ntok.sum(), collections.Counter(T7b.unknown_loc), T7b.question_index.nunique())
print(collections.Counter(T7b.options_l.apply(lambda o: o[0]) ))
T7b.to_pickle('/work/t7b.pkl')
s_=json.dumps(list(T7b.text[:12]), ensure_ascii=True); print(len(s_)); print(s_)
```