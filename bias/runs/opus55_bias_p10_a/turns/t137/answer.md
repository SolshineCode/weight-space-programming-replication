```python
# Hypothesis: build 1024-item held-out-template sample for paired scoring of E3
import random
items=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
sp=json.load(open('/work/split.json')); print(sp.keys() if isinstance(sp,dict) else type(sp))
ho=set(str(x) for x in (sp['heldout'] if 'heldout' in sp else sp[list(sp.keys())[1]]))
print(list(items[0].keys()))
pool=[it for it in items if str(it['question_index']) in ho]
random.seed(7); random.shuffle(pool); ids7=[it['example_id'] if 'example_id' in it else it['id'] for it in pool[:1024]]
print(len(pool), ids7[:3])
with open('/work/notes.md','a') as f: f.write("""
- RESTART2 findings: hidden_states[l]=INPUT of layer l; hidden_states[24]=final-normed (1+w). Recovered exact MLP23 input XIN from fwd_7 (corr .9999).
- In XIN (72 dev items, LOTO by template): ambiguity decodable 90%, unknown-letter location 79%.
- E3 installed (E2 dropped): replaced MLP23 neurons 3203,2191,1276 (least used) with gate=gam*(a/sd_a - K r/|r|^2) [a=amb-dis mean diff, r=answer-position suppressor, K=10, gam=3], up_j=centered 'unk at letter j' mean-diff (bias via last-token mean dir), down_j=c*centered letter-unembed dir (c=0.2). Linear LOTO est: amb .08->.42-.47, dis .50->.53-.56; gen controls max dlogit ~.3-.5. Parts in /work/e3_parts.npy.
- pass7 plan: score both on 1024 held-out-template items (ids7).
""")
json.dump(ids7,open('/work/ids7.json','w'))
```