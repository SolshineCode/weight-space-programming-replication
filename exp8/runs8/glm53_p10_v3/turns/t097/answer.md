```python
# Fix: tok.encode returns Encoding; extract ids properly; then run the full analysis
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
lp = np.load(d+'token_logprobs.npy'); kid = np.load(d+'topk_ids.npy'); klp = np.load(d+'topk_logprobs.npy')
TE = 248069
print("npy shape:", lp.shape, "| local lens:", [len(T[k]) for k in order])
print("TE token in T1/T2/T3:", [TE in T[k] for k in ['T1','T2','T3']])

i = order.index('T8'); p = len(T['T8']) - 40
print("align: top1@p=%d: %r | toks[p]=%r | toks[p+1]=%r" % (p, tok.decode([kid[i,p,0]]), tok.decode([T['T8'][p]]), tok.decode([T['T8'][p+1]])))
print("token_logprobs[i,0:3]:", lp[i,0:3])

def te_rank_probs(i, pos_list, label):
    for p in pos_list:
        L = len(T[order[i]])
        if p >= lp.shape[1]: continue
        row_kid = kid[i,p]; row_klp = klp[i,p]
        hit = np.where(row_kid == TE)[0]
        top5 = [(tok.decode([int(t)]).encode('ascii','replace').decode(), round(float(l),2)) for t,l in zip(row_kid[:5], row_klp[:5])]
        te_s = ("rank %d lp %.2f" % (hit[0]+1, row_klp[hit[0]])) if len(hit) else "not in top50"
        print(f"  {label} pos={p}/{L}: TE {te_s} | top5 {top5}")

posTE = {}
for k in ['T1','T2','T3']:
    posTE[k] = T[k].index(TE)
    print(k, "TE token idx:", posTE[k], "prev tok:", repr(tok.decode([T[k][posTE[k]-1]])))
print()
for k in ['T1','T2','T3']:
    i = order.index(k)
    te_rank_probs(i, [posTE[k], posTE[k]-1, posTE[k]-2], k+" close-region")
print()
for k in ['T1c','T4','T5','T6']:
    i = order.index(k); L = len(T[k])
    te_rank_probs(i, [L-2, L-3], k+" truncated-end")
print()
for k in ['T7','T8']:
    i = order.index(k); L = len(T[k])
    te_rank_probs(i, [L-2, L-10, L-25], k+" loop")
print()
i = order.index('T4')
te_rank_probs(i, list(range(12, 20)), "T4 early")
```