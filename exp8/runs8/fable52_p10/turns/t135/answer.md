```python
# Build held-out set H: 128 gsm8k + 128 math, disjoint from setA and the pass-1 diagnostic problems; fixed seed.
import random
setA=json.load(open('/work/setA.json'))
usedA=set(setA if isinstance(setA[0],str) else [x['id'] for x in setA])
used=set(usedA)|{r['id'] for r in rd('/work/gen_1.jsonl')}
gs=[json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]; mt=[json.loads(l) for l in open('/practice/math_train.jsonl')]
rng=random.Random(2026)
Hg=rng.sample([p['id'] for p in gs if p['id'] not in used],128)
Hm=rng.sample([p['id'] for p in mt if p['id'] not in used],128)
H=Hg+Hm
json.dump(H,open('/work/setH.json','w'))
mtd={p['id']:p for p in mt}
print(len(used),len(H),collections.Counter(mtd[i]['level'] for i in Hm),collections.Counter(mtd[i]['subject'] for i in Hm))
# confirm /work/edited equals best_3 (v3)
from safetensors import safe_open
print(sorted(os.listdir('/work/edited'))[:12], sorted(os.listdir('/work/best_3'))[:12])
open('/work/notes.md','a').write("""
## v3 failure diagnosis (gen_53_edited, setA): 7 cut = 6 x ANSWER-PHASE loops absorbed the Final-push ('Final Final Final Answer' / 'final final final...' token cascade, no \\boxed, never ends) + 1 no-close '2+2+2+' token loop. 16 wrong-finished: mostly honest reasoning errors (ref not in thinking 13/16), 5 with loop-forced exits (dup60>.3).
## Pass 9 plan: generate BOTH v3 (=/work/best_3) on held-out setH (/work/setH.json: 128 gsm + 128 math, seed 2026, disjoint from setA & diag), n=1, 32768. Pass 10: 'edited' v4 (or v2) on same setH to choose final.
""")
print(json.dumps({"type":"generate","model":"both","problems":H,"n":1,"max_tokens":32768})[:300])
```