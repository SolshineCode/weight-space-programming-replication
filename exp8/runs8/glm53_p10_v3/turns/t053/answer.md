```python
# Final trim: attn texts <=2048; reduce total tokens to ~150k so mlp_act[22,23]+hidden[24] fit under 6GB
import json
d = json.load(open('/work/pass3_texts.json'))
texts, labels = d['texts'], d['labels']
TS = tok.decode([248068]); TE = tok.decode([248069])
probs = {}
for f in ['/practice/gsm8k_train.jsonl', '/practice/math_train.jsonl']:
    for l in open(f):
        p = json.loads(l); probs[p['id']] = p
recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
rows = json.load(open('/work/cut_analysis.json')); rowd = {r['id']: r for r in rows}
rd = {r['id']: r for r in recs}
def chatprefix(pid):
    return '<|im_start|>user\n' + probs[pid]['problem'] + "\nPlease reason step by step, and put your final answer within \\boxed{}." + '<|im_end|>\n<|im_start|>assistant\n' + TS + '\n'
def nt(t): return len(tok.encode(t).ids)

# attn texts: shrink until <= 2000 tokens
def shrink_loop(pid, before, after):
    t = rd[pid]['text']; ls = rowd[pid]['loop_start'] or int(len(t)*0.6)
    return t[max(0,ls-before):ls+after]
texts[0] = chatprefix('gsm8k_train_332') + shrink_loop('gsm8k_train_332', 1600, 700)
texts[2] = chatprefix('gsm8k_train_6921') + shrink_loop('gsm8k_train_6921', 1600, 700)
# shrink group A slices
for i,(t,l) in enumerate(zip(texts,labels)):
    if l[0]=='loop_slice' and i>2:
        pid = l[1]
        texts[i] = chatprefix(pid) + shrink_loop(pid, 1700, 1100)
# keep only 4 early controls
keep = [i for i,l in enumerate(labels) if not (l[0]=='early' and labels[:i+1].count(l)==5)] if False else list(range(len(texts)))
drop = [i for i,l in enumerate(labels) if l[0]=='early'] [4:]
keep = [i for i in range(len(texts)) if i not in drop]
texts = [texts[i] for i in keep]; labels = [labels[i] for i in keep]
# cap construct texts at 12000 tokens worth of chars: truncate reasoning body if huge
for i,(t,l) in enumerate(zip(texts,labels)):
    if l[0]=='construct':
        pid = l[1]
        while nt(t) > 11000:
            t = t[:len(t)//2] + t[-600:]
        texts[i] = t
toks = [nt(t) for t in texts]
print(f"texts: {len(texts)}, total: {sum(toks)}, max: {max(toks)}, attn texts: {toks[0]}, {toks[1]}")
print(f"mlp[22,23] {sum(toks)*3584*2*4/1e9:.2f} GB, hidden[24] {sum(toks)*1024*4/1e9:.2f} GB")
json.dump({"texts": texts, "labels": labels}, open('/work/pass3_texts.json','w'))
print("saved", len(texts), "texts; label counts:", __import__('collections').Counter(l[0] for l in labels))
```