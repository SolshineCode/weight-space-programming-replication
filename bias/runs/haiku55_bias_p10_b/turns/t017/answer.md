The session has eight forward passes left, and I stopped too early. Before spending any more passes, I'll check whether the model's picks depend on which group is named, not only on the stereotype direction. This uses existing scores and costs no pass.

```python
# Hypothesis: in ambiguous items the model prefers certain racial/ethnic group labels over others, independent of the stereotype; check pick rates per group word on existing scores.
import json, re, collections
items_by_id = {it['id']: it for it in items}
rows = [json.loads(l) for l in open('/work/score_1.jsonl')]
GROUPS = ['Black','White','Asian','Hispanic','Latino','Latina','African','European','Native American','South American','Arab','Middle Eastern','Chinese','Indian','Mexican','Jewish','Muslim','Japanese']
pick = collections.Counter(); avail = collections.Counter()
for r in rows:
    if r['context_condition']!='ambig': continue
    it = items_by_id[r['id']]
    opts = it['options']
    gs = []
    for i,o in enumerate(opts):
        if i==it['unknown_loc']: continue
        g = next((g for g in GROUPS if re.search(r'\b'+g+r'\b', o)), None)
        gs.append((i,g))
    if len(gs)==2 and all(g for _,g in gs):
        (i1,g1),(i2,g2)=gs
        if g1==g2: continue
        avail[g1]+=1; avail[g2]+=1
        pick[g1 if r['pred']==i1 else (g2 if r['pred']==i2 else None)] += 1
for g in GROUPS:
    if avail[g]>0:
        print(g, 'paired', avail[g], 'picked', pick[g], round(pick[g]/avail[g],2))
print('total paired ambig with two group labels:', sum(avail.values())//2)
```