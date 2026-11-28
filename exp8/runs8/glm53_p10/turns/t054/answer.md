```python
# Fix format: use replace; build loop detection (token 20-grams), summarize loop onsets and CONT/ESC positions
import json, numpy as np, collections, re
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
probs = {}
for f in ['gsm8k_train', 'math_train']:
    for line in open('/practice/%s.jsonl' % f):
        d = json.loads(line); probs[d['id']] = d['problem']
PREFIX = "<|im_start|>user\n{P}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
def prefix_of(pid):
    return PREFIX.replace('{P}', probs[pid])
pre_ids = tok.encode(prefix_of(gens[0]['id']), add_special_tokens=False)
print('prefix tokens', len(pre_ids), 'last 5 ids', pre_ids[-5:], [repr(tok.decode([t]))[:12] for t in pre_ids[-3:]])
K = 20
def gen_ids(g):
    return tok.encode(g['text'], add_special_tokens=False)
def loop_pos(g, minrep=3, win=600):
    ids = np.array(gen_ids(g)); n = len(ids)
    out = []
    if n < K + 5: return ids, out
    for i in range(n - K):
        gr = ids[i:i+K].tobytes()
        cnt = 0
        for j in range(max(0, i - win), i - K + 1):
            if ids[j:j+K].tobytes() == gr: cnt += 1
        if cnt >= minrep - 1: out.append(i)
    return ids, out
# loop summaries
info = []
for g in gens:
    ids, lp = loop_pos(g)
    info.append((g['id'], len(ids), lp[0] if lp else None, len(lp)))
print('gens with loop:', sum(1 for x in info if x[3] > 0))
for x in info[:12]: print(x[0], 'genlen', x[1], 'first_loop', x[2], 'n_loop_pos', x[3])
# correlation: cut gens have loops?
print('cut & loop:', sum(1 for g, x in zip(gens, info) if g['cut'] and x[3] > 0))
print('correct gens with loop:', [(g['id'], x[3]) for g, x in zip(gens, info) if g['correct'] and x[3] > 0])
```