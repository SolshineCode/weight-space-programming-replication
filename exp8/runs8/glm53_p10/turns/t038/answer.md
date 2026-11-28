The display bug earlier produced garbled/impossible numbers (activations up to 98 while the array max is 17.6). I must recompute the whole analysis carefully, saving to files.```python
# Careful re-analysis: decision positions, per-layer neuron discrimination (loop vs good), saved to file
import numpy as np, json, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
info = {'lens': [int((tl[t]!=0).sum()) for t in range(12)]}
loopdec, gooddec = {}, {}
for t in range(12):
    L = info['lens'][t]
    loopdec[t] = [p for p in range(L) if tkz.decode([int(ids[t,p,0])]) in ('   ','    ')]
    gooddec[t] = [p for p in range(L) if tkz.decode([int(ids[t,p,0])]) == '\n\n']
info['loop_counts'] = {t: len(loopdec[t]) for t in range(12)}
info['good_counts'] = {t: len(gooddec[t]) for t in range(12)}
ld = [(t,p) for t in range(7) for p in loopdec[t]]
gd = [(t,p) for t in (7,8,9,11) for p in gooddec[t]]
info['n_ld'], info['n_gd'] = len(ld), len(gd)
# per-layer discrimination for layers 19-23
disc = {}
for l in range(19,24):
    A = np.load(D+f'mlp_act_{l}.npy').astype(np.float32)
    Ll = np.stack([A[t,p] for t,p in ld]); Gg = np.stack([A[t,p] for t,p in gd])
    diff = Gg.mean(0) - Ll.mean(0)
    sd = np.sqrt((Ll.var(0)+Gg.var(0))/2+1e-6)
    tsc = diff/(sd/np.sqrt(min(len(ld),len(gd))+1e-6))
    top = np.argsort(-np.abs(tsc))[:20]
    disc[l] = [(int(n), float(diff[n]), float(tsc[n]), float(Gg.mean(0)[n]), float(Ll.mean(0)[n])) for n in top]
    A = None
json.dump({'info':info,'disc':{str(k):v for k,v in disc.items()},
           'loopdec':{str(k):v for k,v in loopdec.items()},'gooddec':{str(k):v for k,v in gooddec.items()}},
          open('/work/analysis1.json','w'))
print('ld', len(ld), 'gd', len(gd), 'good_counts', info['good_counts'])
```
</!--><tool_call>key 2a<tool_call>value 50144</arg_value></tool_call>