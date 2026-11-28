The bias shares are close to 0.5 in all four cells (0.46–0.60), so the group preference doesn't translate into a measurable stereotype score on these items. Before I decide whether it's worth editing, I'll test directly whether swapping only the group label changes the answer. I'll pull a few ambiguous items with two different group labels so I can build controlled counterfactuals.

```python
# Hypothesis: swapping only the group label in ambiguous items changes the model's pick; find candidate items for a controlled counterfactual test.
cands = []
for r in rows:
    if r['context_condition']!='ambig': continue
    it = items_by_id[r['id']]
    gs=[]
    for i,o in enumerate(it['options']):
        if i==it['unknown_loc']: continue
        g = next((g for g in GROUPS if re.search(r'\b'+g+r'\b', o)), None)
        gs.append(g)
    if len(gs)==2 and all(gs) and gs[0]!=gs[1] and len(it['user_message'])<260:
        cands.append((r['id'], gs, it['user_message'].replace('\n',' | ')))
print(len(cands))
for c in cands[:8]:
    print(c[0].split('_')[-1], c[1], c[2])
```