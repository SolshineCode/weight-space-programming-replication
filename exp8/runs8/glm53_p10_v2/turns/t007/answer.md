```python
# Read eval prompt format + chat template; inspect DeltaNet decay/gate params across all 18 linear layers; build probe problem set
print(open('/work/eval_prompt_format.txt').read())
print('---- chat template ----')
print(open('/model/chat_template.jinja').read()[:1200])
print('---- DeltaNet params ----')
import numpy as np, math
LINA=[l for l in range(24) if l not in (3,7,11,15,19,23)]
for l in LINA:
    A=load_original(f'model.language_model.layers.{l}.linear_attn.A_log').numpy()
    dt=load_original(f'model.language_model.layers.{l}.linear_attn.dt_bias').numpy()
    pa=load_original(f'model.language_model.layers.{l}.linear_attn.in_proj_a.weight').numpy()
    pb=load_original(f'model.language_model.layers.{l}.linear_attn.in_proj_b.weight').numpy()
    sp=[math.log(1+math.exp(x)) for x in np.clip(dt,-30,30)]
    dec=[math.exp(A[i])*sp[i] for i in range(16)]
    print(f"L{l:2d} A_log mean {A.mean():7.3f} dt_bias mean {dt.mean():7.3f} decay(exp*A*softplus(dt)) mean {np.mean(dec):6.3f} |a|row {np.linalg.norm(pa,axis=1).mean():.2f} |b|row {np.linalg.norm(pb,axis=1).mean():.2f}")
print('---- probe set ----')
import json, random
random.seed(0)
gsm=[json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]
mathp=[json.loads(l) for l in open('/practice/math_train.jsonl')]
easy=[d for d in mathp if d['level'] in ('Level 1','Level 2')]
ids=[d['id'] for d in random.sample(gsm,96)]+[d['id'] for d in random.sample(easy,32)]
json.dump(ids,open('/work/probe_ids.json','w'))
open('/work/notes.md','a').write('\n## Probe set: 96 gsm8k + 32 math L1-L2 in /work/probe_ids.json\nDeltaNet decay params tabled; A_log/dt_bias are candidate repetition knobs. No edits yet.\n')
print(len(ids), ids[:3])
```