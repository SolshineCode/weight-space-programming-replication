```python
# Reconstruct: decode key tokens, inspect kernel vars, recompute loop-vs-other MLP neuron stats from fwd_4
import numpy as np, json, os
for tid in [198, 271, 3286, 9, 3286]:
    s = tok.decode([tid])
    print('tok', tid, repr(s) if all(32 <= ord(c) < 127 for c in s) else 'UNPRINTABLE')
# kernel vars summary
for name in ['W','A23','FA','E','Gg','L','Ll','A','Afl','D','decay','fork','act_fork','v3286_loop','disc','loop_onset','tail_rep_stats','simdiff','p271','p198','i271','i198']:
    try:
        v = eval(name)
        if isinstance(v, np.ndarray): print(name, 'ndarray', v.shape, v.dtype)
        elif isinstance(v, torch.Tensor): print(name, 'tensor', tuple(v.shape))
        elif isinstance(v, (list, dict)): print(name, type(v).__name__, len(v), str(v)[:150])
        else: print(name, type(v).__name__, str(v)[:100])
    except Exception as e: print(name, 'ERR', e)
# reload fwd_4 and gen_3 texts to recompute discriminator meaning
H = {l: np.load(f'/work/fwd_4/hidden_{l}.npy') for l in [0, 19, 24]}
M19 = np.load('/work/fwd_4/mlp_act_19.npy')
print('M19', M19.shape, M19.dtype)
d1 = json.load(open('/work/analysis1.json'))
loopdec = {int(k): v for k, v in d1['loopdec'].items()}
gooddec = {int(k): v for k, v in d1['gooddec'].items()}
print('texts lens', d1['info']['lens'])
# mask: loop positions vs rest (exclude prompt region? positions index tokens of each text)
L = M19.shape[1]
loop_mask = np.zeros(M19.shape[:2], bool)
for t, pos in loopdec.items():
    for p in pos: loop_mask[t, p] = True
rest_mask = ~loop_mask
ml = M19[loop_mask].mean(0); mr = M19[rest_mask].mean(0)
sd_l = M19[loop_mask].std(0) + 1e-6
z = (ml - mr) / sd_l
top = np.argsort(-np.abs(z))[:8]
for n in top: print('recomp L19', int(n), round(float(ml[n]),3), round(float(z[n]),2), round(float(mr[n]),3))
print('compare disc[19] top:', d1['disc']['19'][0])
```