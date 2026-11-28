```python
# Notes + pick fresh evaluation set A (seed 1: 32 GSM8K + 32 MATH, disjoint from diag set) for the first paired generation with edit v1.
rng=random.Random(1)
setA=[p['id'] for p in rng.sample([p for p in gs if p['id'] not in diag],32)]+[p['id'] for p in rng.sample([p for p in mt if p['id'] not in diag],32)]
open('/work/notes.md','a').write("""
## Pass 3 (TF EDITED v1 on same 12 texts; /work/fwd_4/)
- P(Wait) at line starts: .07-.93 -> ~.01 (loop pos .93 -> .03); mean logP(Wait) at hi positions -0.91 -> -4.43. Non-Wait tokens: mean dlogprob +0.002, 0.4% change >0.5 nat. P(</think>) at conclusion lines unchanged/slightly up.
- Compensation measured: with 998 ablated, 573 act -6.0 -> -3.9 (so ablating 998 alone nets only ~-0.9 logit; doubling 573 does most).
- Substitutes at those positions now: ' Is', ' Let', ' So'.
## Pass 4 plan: generate BOTH, edit v1 (998 col x0, 573 col x2), setA = random.Random(1): 32 gsm8k + 32 math not in diag; n=1; max_tokens 32768.
""")
json.dump(setA,open('/work/setA.json','w'))
print(json.dumps({"type":"generate","model":"both","problems":setA,"n":1,"max_tokens":32768}))
```