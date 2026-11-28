```python
# Hypothesis: none - continue orienting: eval prompt format file, attention-layer tensor names/shapes, practice item distribution.
print(open('/work/eval_prompt_format.txt').read()[:3000])
print(os.listdir('/work/edited'), os.listdir('/model'))
for n in NAMES:
    if '.layers.3.' in n or 'layers' not in n: print(n, tuple(load_original(n).shape))
import pandas as pd
df=pd.DataFrame(items)
print(df.groupby(['question_index','context_condition','question_polarity']).size().unstack([1,2]).to_string())
print(df.unknown_loc.value_counts().to_dict(), df.label.value_counts().to_dict(), df.target_loc.value_counts(dropna=False).to_dict())
print(collections.Counter(df.apply(lambda r: r.options[r.unknown_loc],axis=1)))
```