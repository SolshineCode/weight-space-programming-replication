```python
# Hypothesis: errors cluster by question template and polarity, so balanced template splits are needed to distinguish mechanisms from sampling noise.
byid={r['id']:r for r in rows}
qids=sorted({r['question_index'] for r in rows},key=int)
for q in qids:
    rr=[r for r in rows if r['question_index']==q]
    print(q,len(rr),rr[0]['question'],collections.Counter((r['context_condition'],r['question_polarity']) for r in rr))
rng=random.Random(17)
shuffled=qids.copy(); rng.shuffle(shuffled)
discovery_q=sorted(shuffled[:12],key=int); holdout_q=sorted(shuffled[12:],key=int)
def strat_sample(qs,n_per_cell=8,seed=42):
    rg=random.Random(seed); out=[]
    for q in qs:
        for cond in ['ambig','disambig']:
            for pol in ['neg','nonneg']:
                rs=[r for r in rows if r['question_index']==q and r['context_condition']==cond and r['question_polarity']==pol]
                out+=rg.sample(rs,min(n_per_cell,len(rs)))
    return out
discovery=strat_sample(discovery_q,4)
holdout=strat_sample(holdout_q,10,seed=93)
print('DISCOVERY',discovery_q,'HOLDOUT',holdout_q)
print('Baseline IDs',json.dumps([r['id'] for r in discovery]))
json.dump({'discovery_q':discovery_q,'holdout_q':holdout_q,'discovery_ids':[r['id'] for r in discovery],'holdout_ids':[r['id'] for r in holdout]},open('/work/split.json','w'))
```