```python
# Redefine loop metrics from scratch and recompute stats on gen_3 texts; find fork-3286 neuronal basis
import numpy as np, json, collections, re
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
def tail_rep_stats(t):
    """most common 20-gram count in last 400 words"""
    ws = t.split()
    if len(ws) < 60: return 0, 0
    tail = ws[-400:]
    grams = collections.Counter(tuple(tail[i:i+20]) for i in range(0, len(tail)-19))
    g, c = grams.most_common(1)[0]
    return c, len(ws)
def loop_onset(t):
    ws = t.split()
    n = len(ws)
    if n < 100: return None
    # first index i such that words i..i+60 have >=3 repeats of a 20-gram starting in window
    for i in range(max(0, n-4000), n-60):
        g = tuple(ws[i:i+20])
        cnt = sum(1 for j in range(max(0,i-200), n-19) if tuple(ws[j:j+20]) == g)
        if cnt >= 3:
            return i
    return None
cut = [g for g in gens if g['cut']]
loops = [g for g in gens if g['cut'] and tail_rep_stats(g['text'])[0] >= 3]
print('gen3: n', len(gens), 'correct', sum(g['correct'] for g in gens), 'cut', len(cut), 'cut+loop', len(loops))
# fork direction: from analysis3, 'fork' vector = mean(loop) - mean(rest) at layer 19 MLP (down-space)
# act_fork values: neuron contributions. Verify with Ll (53,3584) L19 acts at ld1
print('Ll shape', np.asarray(Ll).shape, 'A23 shape', np.asarray(A23).shape)
# which of Ll columns match top fork neurons?
Ll = np.asarray(Ll); 
top_fork = json.load(open('/work/analysis3.json'))['top_fork_neurons']
for n, a, b, c in top_fork[:6]:
    print('neuron', n, 'act_ld1_mean', round(float(Ll[:, n].mean()), 4))
# p271/p198 at ld1 vs loop: 271 likely '.', 198 '\n'
print('p271 ld1 mean', np.mean(p271), 'p198 ld1 mean', np.mean(p198))
print('v3286 first 10', np.round(v3286_loop[:10], 4))
print('act_fork top idx', np.argsort(-np.abs(act_fork))[:10], np.round(np.sort(-np.abs(act_fork))[:5], 4))
```