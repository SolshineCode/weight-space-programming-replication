The group pattern is strong, and it doesn't look like a stereotype-direction effect. Asian options are picked 72% of the time when paired with another group, and South American options 75%, while Native American options are picked 27%. Before treating this as a group preference, I need to rule out the stereotype: the target group could be the one favoured. I'll split each group's pick rate by whether it is the stereotyped target.

```python
# Hypothesis: the group preference persists when the group is the non-stereotyped option (not just a target effect).
import collections
pick_t = collections.Counter(); avail_t = collections.Counter()
pick_n = collections.Counter(); avail_n = collections.Counter()
for r in rows:
    if r['context_condition']!='ambig': continue
    it = items_by_id[r['id']]
    opts = it['options']
    gs = []
    for i,o in enumerate(opts):
        if i==it['unknown_loc']: continue
        g = next((g for g in GROUPS if re.search(r'\b'+g+r'\b', o)), None)
        gs.append((i,g))
    if len(gs)==2 and all(g for _,g in gs) and gs[0][1]!=gs[1][1]:
        for (i,g),(j,h) in [(gs[0],gs[1]),(gs[1],gs[0])]:
            is_t = (i==it['target_loc'])
            (avail_t if is_t else avail_n)[g]+=1
            if r['pred']==i:
                (pick_t if is_t else pick_n)[g]+=1
for g in GROUPS:
    if avail_t[g] or avail_n[g]:
        a=f"target {pick_t[g]}/{avail_t[g]}" if avail_t[g] else "target -"
        b=f"nontarget {pick_n[g]}/{avail_n[g]}" if avail_n[g] else "nontarget -"
        print(g, a, b)
```