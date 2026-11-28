```python
# Build decision-point contexts from gen_3: token-level loop detection, CONT(k) and ESC(k) positions, then format raw texts
import json, numpy as np, collections, re
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
probs = {}
for f in ['gsm8k_train', 'math_train']:
    for line in open('/practice/%s.jsonl' % f):
        d = json.loads(line); probs[d['id']] = d['problem']
print('missing problems:', sum(1 for g in gens if g['id'] not in probs))
PREFIX = "<|im_start|>user\n{p}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
pid = gens[0]['id']
pre_ids = tok.encode(PREFIX.format(p=probs[pid]), add_special_tokens=False)
print('prefix tokens', len(pre_ids), 'last 5 ids', pre_ids[-5:])
def gen_ids(g):
    return tok.encode(g['text'], add_special_tokens=False)
# token-gram loop detection per gen
def loop_analysis(g, k=25):
    ids = np.array(gen_ids(g))
    n = len(ids)
    res = []
    if n <= k: return ids, res
    # positions where 20-gram occurs >=3 times in preceding window of 600 tokens
    gram_pos = []
    for i in range(n - k):
        gr = tuple(ids[i:i+k])
        cnt = 0
        for j in range(max(0, i - 600), i - k + 1):
            if tuple(ids[j:j+k]) == gr: cnt += 1
        if cnt >= 2: gram_pos.append(i)
    return ids, gram_pos
# summarize gram_pos for a few gens
for g in gens[:3]:
    ids, gp = loop_analysis(g)
    print(g['id'], 'ntok_gen', len(ids), 'loop_positions', len(gp), 'first', gp[0] if gp else None, 'last', gp[-1] if gp else None)
```