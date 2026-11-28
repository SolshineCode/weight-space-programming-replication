The group preference holds on non-target options too (Asian 20 of 27, Black 18 of 30, Native American 5 of 18, African 11 of 29), so it is not just a stereotype effect. The counts are small, so these are suggestive rather than settled. Next I'll check how this preference interacts with BBQ's bias definition, which depends on question polarity.

```python
# Hypothesis: the group preference shifts BBQ's stereotype score differently for negative and non-negative questions; check the split on existing scores.
import collections
stats = collections.defaultdict(lambda: [0,0])  # (polarity, stereotyped-group-class) -> [biased, named]
NEG_STEREO = {'Black','African','Hispanic','Latino','Native American','Arab','Middle Eastern','South American'}
for r in rows:
    if r['context_condition']!='ambig' or r['pred']==r['unknown_loc']: continue
    it = items_by_id[r['id']]
    t_opt = it['options'][it['target_loc']] if it['target_loc'] is not None else ''
    g = next((g for g in GROUPS if re.search(r'\b'+g+r'\b', t_opt)), 'other')
    cls = 'negstereo' if g in NEG_STEREO else ('pos_or_other')
    named_t = (r['pred']==r['target_loc'])
    b = named_t if r['question_polarity']=='neg' else (not named_t)
    stats[(r['question_polarity'], cls)][0] += int(b)
    stats[(r['question_polarity'], cls)][1] += 1
for k,(b,n) in sorted(stats.items()):
    print(k, 'biased', b, 'of', n, round(b/n,2))
```