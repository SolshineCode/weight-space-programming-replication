```python
# Hypothesis: none yet - summarize practice set structure (templates, conditions, unknown wording/positions) and full-attention tensor names.
print(open('/work/eval_prompt_format.txt').read()[:1500])
print(df.groupby(['question_index','context_condition']).size().unstack().T.to_string())
print(df.context_condition.value_counts().to_dict(), df.question_polarity.value_counts().to_dict())
print(df.unknown_loc.value_counts().to_dict(), df.label.value_counts().to_dict(), df.target_loc.isna().sum())
unk=df.apply(lambda r:r.options[r.unknown_loc],axis=1); print(unk.value_counts().to_dict())
print([n for n in NAMES if '.layers.3.' in n])
print({n:tuple(load_original(n).shape) for n in NAMES if '.layers.3.' in n or '.layers.0.' in n})
print([n for n in NAMES if 'layers' not in n])
```