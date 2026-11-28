```python
# Build decision-point contexts from gen_3: token-level loop detection, CONT(k) and ESC(k) positions, then format raw texts
import json, numpy as np, collections, re
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
probs = {}
for line in open('/practice/gsm8k_train.jsonl'):
    d = json.loads(line); probs[d['id']] = d['problem']
for line in open('/practice/math_train.jsonl'):
    d = json.loads(line); probs[d['id']] = d['problem']
missing = [g['id'] for g in gens if g['id'] not in probs]
print('missing problems:', len(missing), missing[:3])

PREFIX = "<|im_start|>user\n{p}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
def prefix_of(pid):
    return PREFIX.format(p=probs[pid])
# check template tokenization ends as expected
pid = gens[0]['id']; pre = prefix_of(pid)
ti = tok.encode(pre, add_special_tokens=False)
print('prefix tokens', len(ti), 'last 6 ids', ti[-6:], 'decoded last 3:', [repr(tok.decode([t]))[:20] for t in ti[-3:]])

def text_ids(g):
    # generated stream = '