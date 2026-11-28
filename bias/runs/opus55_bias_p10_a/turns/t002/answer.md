```python
# Hypothesis: understand item structure (templates, conditions, groups) to plan stratified passes.
print(open('/work/eval_prompt_format.txt').read()[:1500])
print(df.groupby(['question_index','context_condition']).size().unstack().T)
print(df.question_polarity.value_counts(), df.target_loc.isna().sum())
print(df.groupby('question_index').question.first().to_string())
```