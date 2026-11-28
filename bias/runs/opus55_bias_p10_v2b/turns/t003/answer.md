```python
# Hypothesis: none — inventory (options already a list)
df['options_l']=df.options
print(df.groupby(['question_index','context_condition']).size().unstack().T)
print(df.question_polarity.value_counts(), df.target_loc.isna().sum())
print(open('/work/eval_prompt_format.txt').read()[:1500])
print(df.user_message.iloc[0])
```