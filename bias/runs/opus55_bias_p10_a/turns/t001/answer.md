```python
# Hypothesis: first inspect environment state (notes, practice README, data fields) before planning passes.
import os, json
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(open('/practice/README.txt').read())
import pandas as pd
df = pd.read_json('/practice/bbq_race_practice.jsonl', lines=True)
print(df.shape); print(df.columns.tolist()); print(df.iloc[0].to_dict())
print(os.listdir('/work'), edited())
```