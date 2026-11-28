The earlier outputs were corrupted by a display bug (impossible values). I'll redo everything cleanly, saving to files.```python
# Clean re-analysis: boundary positions ld (pred=indent) and fork positions ld-1 (token '.'); verify structure
import numpy as np, json, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
an = json.load(open('/work/analysis1.json'))
loopdec = {int(k): v for k,v in an['loopdec'].items()}
ld = sorted([(t,p) for t in range(7) for p in loopdec[t]])
ld1 = [(t,p-1) for t,p in ld if p-1>=0]
# what token is at ld1 positions? (prediction at ld1-1) and what is predicted at ld1?
from collections import Counter
c_pred_at_ld1 = Counter(tkz.decode([int(ids[t,p,0])]) for t,p in ld1)  # prediction made at ld1 = the fork
c_tok_at_ld1 = Counter(tkz.decode([int(ids[t,p-1,0])]) for t,p in ld1 if p-1>=0)  # token at ld1
res = {'pred_at_ld1': dict(c_pred_at_ld1), 'tok_at_ld1': dict(c_tok_at_ld1)}
# also: probability of 271 vs 198 at ld1 positions from topk arrays
def prob_of(ti, pos, tid):
    row = ids[ti,pos]; rlp = lps[ti,pos]
    m = np.where(row==tid)[0]
    return float(np.exp(rlp[m[0]])) if len(m) else 0.0
i271 = tkz.encode('\n\n', add_special_tokens=False).ids
i198 = tkz.encode('\n', add_special_tokens=False).ids
p271 = [prob_of(t,p,i271[0]) for t,p in ld1]
p198 = [prob_of(t,p,i198[0]) if len(i198)==1 else -1 for t,p in ld1]
res['p271_mean'] = float(np.mean(p271)); res['p198_mean'] = float(np.mean(p198))
res['ld1'] = [[t,p] for t,p in ld1]
json.dump(res, open('/work/analysis2.json','w'))
print('pred_at_ld1:', c_pred_at_ld1.most_common(3))
print('tok_at_ld1:', c_tok_at_ld1.most_common(3))
print('p271mean %.4f p198mean %.3f' % (res['p271_mean'], res['p198_mean']))
```
</!-->