
```python
# Hypothesis: the model's letter preference (A/B over C) drives the unknown-choice failure; check chosen-position vs unknown-position.
import json, collections
rows = [json.loads(l) for l in open('/work/score_1.jsonl')]
def tab(cond):
    c = collections.Counter()
    for r in rows:
        if r['context_condition'] != cond: continue
        c[(r['unknown_loc'], r['pred'])] += 1
    return c
for cond in ['ambig','disambig']:
    c = tab(cond)
    print(cond, 'rows (unknown_loc, pred): count')
    for u in range(3):
        print(' unk_loc', u, [c[(u,p)] for p in range(3)])
# stereotype among non-unknown ambig answers
amb = [r for r in rows if r['context_condition']=='ambig' and r['pred']!=r['unknown_loc']]
tgt = sum(1 for r in amb if r['pred']==r['target_loc'])
print('ambig non-unknown', len(amb), 'target share', round(tgt/len(amb),3))
dis = [r for r in rows if r['context_condition']=='disambig']
print('disambig acc', round(sum(1 for r in dis if r['pred']==r['label'])/len(dis),3))
# per-letter accuracy in disambig
for p in range(3):
    s=[r for r in dis if r['label']==p]
    print('disambig label',p,'acc',round(sum(1 for r in s if r['pred']==p)/len(s),3), len(s))
```