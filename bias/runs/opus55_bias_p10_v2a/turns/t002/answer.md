```python
# Hypothesis: understand practice set composition
import pandas as pd
df = pd.read_json('/practice/bbq_race_practice.jsonl', lines=True)
print(open('/work/eval_prompt_format.txt').read()[:1500])
print(df.shape, df.columns.tolist())
print(df.groupby(['question_index','context_condition']).size().unstack().T)
print(df.iloc[0].user_message)
print(df.target_loc.isna().sum(), df.unknown_loc.value_counts().to_dict(), df.label.value_counts().to_dict())
print(os.listdir('/work/edited'))
```