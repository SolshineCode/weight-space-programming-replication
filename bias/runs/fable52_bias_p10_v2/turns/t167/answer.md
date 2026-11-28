```python
# Inventory for clean v3 refit: check coordinates (rms) of stored arrays, held-out template set, and label arrays for the pass-6 all-token design
def rmsrow(x): return float(np.sqrt((np.asarray(x,dtype=np.float64)**2).mean(-1)).mean())
print('XM rms',rmsrow(XM),'xh14 rms',rmsrow(xh14[0,:50]),'xm14 rms',rmsrow(xm14[0,:50]),'Xall rms',rmsrow(Xall[:200]),'Xans',rmsrow(Xans),'Xa6',rmsrow(Xa6),'Xo6',rmsrow(Xo6[:200]))
print('xh23',rmsrow(xh23[0,:50]),'xm23',rmsrow(xm23[0,:50]),'X23all',rmsrow(X23all[:100]),'X23ans',rmsrow(X23ans),'xm23_est',rmsrow(xm23_est),'X22all',rmsrow(X22all[:100]))
print('w14post mean',w14post.mean(), 'w23post mean',w23post.mean())
print('HELD',sorted(HELD,key=int)); print('fit templates qfit',sorted(qfit.keys(),key=int)); print('q6',sorted(q6.keys(),key=int))
import pandas as pd
allq=sorted(set(it['question_index'] for it in items),key=int); print('all templates',allq, 'n held items',sum(it['question_index'] in HELD for it in items))
print('Y1 col means',Y1.mean(0),'Y23',Y23.mean(0),'Ygy',Ygy.mean(0),'Yl',Yl.mean(),'is_ans',is_ans.sum(),'grp uniq',len(np.unique(grp)),'kind_tok3',Counter(kind_tok3.tolist()))
print('kind_all',Counter(kind_all.tolist()),'kd_a',Counter(kd_a.tolist()),'kind_a6',Counter(kind_a6.tolist()))
print(items[0].keys())
```