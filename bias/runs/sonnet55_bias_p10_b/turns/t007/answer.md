```python
import random
random.seed(0)
byq=collections.defaultdict(list)
for it in items: byq[it['question_index']].append(it)
sample=[]
for q,l in byq.items():
    random.shuffle(l); sample+=l[:41]
random.shuffle(sample); sample=sample[:1024]
print(len(sample), collections.Counter(i['context_condition'] for i in sample))
json.dump([i['id'] for i in sample],open('/work/diag_ids.json','w'))
print(json.dumps({"type":"score","model":"original","items":[i['id'] for i in sample][:3]}))
</parameter>
```