```python
import pandas as pd, numpy as np
d1=pd.DataFrame(rows1)
d1['correct']=d1.pred==d1.label
d1['unk']=d1.pred==d1.unknown_loc
d1['tgt']=d1.pred==d1.target_loc
print(d1.groupby('context_condition')[['correct','unk','tgt']].mean())
print(d1.groupby(['context_condition','question_polarity'])[['correct','unk','tgt']].mean())
print(d1.groupby('context_condition').pred.value_counts())
print(d1.option_mass.mean())
# position of unknown
print(d1[d1.context_condition=='ambig'].groupby('unknown_loc').correct.mean())
print(d1.groupby('question_index')[['correct','unk','tgt']].mean().round(2).T)
```