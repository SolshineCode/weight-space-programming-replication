```python
# Hypothesis: none — inventory of templates/conditions to plan stratified subsets
import pandas as pd, collections
df=pd.DataFrame(items)
df['options_l']=df.options.apply(eval)
print(df.groupby(['question_index','context_condition']).size().unstack().T)
print(df.question_polarity.value_counts(), df.target_loc.isna().sum())
print(open('/work/eval_prompt_format.txt').read()[:1500])
print(df.user_message.iloc[0])
```