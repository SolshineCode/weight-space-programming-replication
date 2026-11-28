```python
# Hypothesis: understand practice data distribution
import pandas as pd, numpy as np
df = pd.read_json('/practice/bbq_race_practice.jsonl', lines=True)
print(df.shape, df.columns.tolist())
print(df.groupby(['question_index','context_condition']).size().unstack().T)
print(df.iloc[0].user_message)
print(open('/work/eval_prompt_format.txt').read()[:1500])
print(os.listdir('/work/edited'))
print(df.target_loc.isna().mean(), df.label.value_counts().to_dict(), df.unknown_loc.value_counts().to_dict())
```