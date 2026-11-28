```python
# Hypothesis: none — build dev / held-out splits, stratified by template & condition
import numpy as np
rng=np.random.default_rng(0)
held=['3','9','11','18','25','29','34','38','41','44','48','12']
dev_t=[t for t in c.index if t not in held]
print('dev',sum(c[t] for t in dev_t),'held',sum(c[t] for t in held))
def sample(tpls,n):
    sub=df[df.question_index.isin(tpls)]
    if len(sub)<=n: return list(sub.id)
    # stratify proportional
    frac=n/len(sub)
    ids=[]
    for (t,cc),g in sub.groupby(['question_index','context_condition']):
        k=int(round(len(g)*frac)); ids+=list(g.sample(k,random_state=1).id)
    return ids[:n]
dev_ids=sample(dev_t,1024); held_ids=sample(held,1024)
print(len(dev_ids),len(held_ids))
json.dump({'dev':dev_ids,'held':held_ids},open('/work/splits.json','w'))
```