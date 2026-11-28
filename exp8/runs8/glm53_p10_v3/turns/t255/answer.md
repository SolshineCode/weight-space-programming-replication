```python
# Examine context at the flip positions for alpha=1.2 (a mild edit) to judge when TE would fire
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}
targets = {0:137, 2:171, 3:135, 4:224, 5:144, 6:211, 7:144, 8:191}
for r in [0,2,3,4,5,6,7,8]:
    t = targets[r]
    L = lens[r]
    ids = np.array(rowenc[rowname[r]].ids)
    txt = tok.decode(ids[max(0,t-60):t+2])
    s = v2 @ a23[r, t]
    print(f"== {rowname[r]} flip@t{t} s={s:.1f}")
    print("   ", repr(txt[-230:]))
```