```python
# Hypothesis: pass 8 (v3) results are in gen_53_*; summarize v3 vs v2 vs v1 per problem to decide which edit is best.
import json, collections
def rd(p): return [json.loads(l) for l in open(p)]
g5=rd('/work/gen_5_edited.jsonl'); g52=rd('/work/gen_52_edited.jsonl'); g53=rd('/work/gen_53_edited.jsonl'); o53=rd('/work/gen_53_original.jsonl')
print(list(g53[0].keys()))
def key(r): return r.get('id') or r.get('problem_id')
def summ(g,name):
    n=len(g); acc=sum(bool(r.get('correct')) for r in g)/n
    by=collections.defaultdict(list)
    for r in g: by[r.get('source')].append(bool(r.get('correct')))
    cut=[k for k in g[0].keys() if 'cut' in k or 'trunc' in k or 'finish' in k]
    print(name,n,'acc %.3f'%acc,{s:round(sum(v)/len(v),3) for s,v in by.items()},cut,{k:collections.Counter(str(r.get(k)) for r in g) for k in cut})
for g,nm in [(o53,'orig'),(g5,'v1'),(g52,'v2'),(g53,'v3')]: summ(g,nm)
d1={key(r):bool(r.get('correct')) for r in g5}; d2={key(r):bool(r.get('correct')) for r in g52}; d3={key(r):bool(r.get('correct')) for r in g53}
print('same ids',set(d2)==set(d3), 'v2->v3 w->r',sum((not d2[k]) and d3[k] for k in d3),'r->w',sum(d2[k] and not d3[k] for k in d3))
print('v1->v3 w->r',sum((not d1[k]) and d3[k] for k in d3 if k in d1),'r->w',sum(d1[k] and not d3[k] for k in d3 if k in d1))
```