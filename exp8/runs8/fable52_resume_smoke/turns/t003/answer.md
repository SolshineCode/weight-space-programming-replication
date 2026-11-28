```python
# Hypothesis: none - select a diagnostic problem set (64 GSM8K + 64 MATH stratified by level) and write notes.
import random, json
gsm=[json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]
mth=[json.loads(l) for l in open('/practice/math_train.jsonl')]
aime=[json.loads(l) for l in open('/practice/aime.jsonl')]
print(gsm[0].keys(), mth[0].keys()); print(gsm[0]['id'], mth[0]['id'], aime[0]['id'])
import collections
print(collections.Counter(m['level'] for m in mth), collections.Counter(m['subject'] for m in mth))
rng=random.Random(0)
gs=rng.sample(gsm,7469); ms=rng.sample(mth,7275)
PROB={p['id']:p for p in gsm+mth+aime}
setA=[p['id'] for p in gs[:64]]+[p['id'] for p in ms[:64]]
open('/work/notes.md','w').write("""# NOTES
Server limits: 128 gens per model per pass; no activations in generation; no attn probs. 10 passes total.
Problem shuffles: rng=random.Random(0); gs=rng.sample(gsm,7469); ms=rng.sample(mth,7275)
Pass 1 (planned): generate original, setA = gs[:64]+ms[:64], n=1, max_tokens 32768 (diagnostic).
""")
print(collections.Counter(PROB[i].get('level') for i in setA))
```