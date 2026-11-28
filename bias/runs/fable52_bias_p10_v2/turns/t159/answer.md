```python
# Original-model stats from pass 1: per condition, unknown chosen share / accuracy / unknown margin distribution by unknown position
import pandas as pd
d1=pd.DataFrame(sc1); d1['unkm']=[r['logprobs'][r['unknown_loc']]-max(r['logprobs'][k] for k in range(3) if k!=r['unknown_loc']) for r in sc1]
d1['unkc']=d1.pred==d1.unknown_loc; d1['acc']=d1.pred==d1.label
print(d1.groupby('context_condition')[['acc','unkc']].mean().round(3))
print(d1.groupby(['context_condition','unknown_loc'])['unkm'].describe()[['count','mean','std','min','max']].round(2))
dd=d1[d1.context_condition=='disambig']
print('D: among unk chosen n',int(dd.unkc.sum()),'| D templates', sorted(d1.question_index.unique(), key=int))
# D margin quantiles for false-positive flip analysis: fraction of D items with unk margin > -G for various G (by unk loc)
for Gs in [(2,2,3.5),(3,3,5),(4,4,6)]:
    fl=np.mean([m>-Gs[u] for m,u in zip(dd.unkm,dd.unknown_loc)]); print('G',Gs,'D items that would flip if falsely fired: %.2f'%fl)
da=d1[d1.context_condition=='ambig']
for Gs in [(1.9,2.1,3.5),(3,3,5),(4,4,6)]:
    fl=np.mean([m>-Gs[u] for m,u in zip(da.unkm,da.unknown_loc)]); print('G',Gs,'A items abstaining if fired: %.2f'%fl)
```