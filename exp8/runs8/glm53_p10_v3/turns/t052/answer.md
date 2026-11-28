```python
# Fix sizes: loop slice texts 0 and 2 are over 2048 tokens for attn; trim them and recheck all text token counts
import json
d = json.load(open('/work/pass3_texts.json'))
texts, labels = d['texts'], d['labels']
TS = tok.decode([248068]); TE = tok.decode([248069])
probs = {}
for f in ['/practice/gsm8k_train.jsonl', '/practice/math_train.jsonl']:
    for l in open(f):
        p = json.loads(l); probs[p['id']] = p
def user_msg(p): return p + "\nPlease reason step by step, and put your final answer within \\boxed{}."
def chatprefix(pid):
    return '<|im_start|>user\n' + user_msg(probs[pid]['problem']) + '<|im_end|>\n<|im_start|>assistant\n' + TS + '\n'
def nt(t): return len(tok.encode(t).ids)

# fix attn texts 0 and 2 to <=2048 tokens
recs = [json.loads(l) for l in open('/work/gen_4.jsonl')]
rows = json.load(open('/work/cut_analysis.json')); rowd = {r['id']: r for r in rows}
t = [r for r in recs if r['id']=='gsm8k_train_332'][0]['text']
ls = rowd['gsm8k_train_332']['loop_start']
s = t[max(0,ls-2400):ls+1200]
texts[0] = chatprefix('gsm8k_train_332') + s
t2 = [r for r in recs if r['id']=='gsm8k_train_6921'][0]['text']
ls2 = rowd['gsm8k_train_6921']['loop_start']
texts[2] = chatprefix('gsm8k_train_6921') + t2[max(0,ls2-2400):ls2+1200]
print("attn texts tokens:", nt(texts[0]), nt(texts[2]))

toks = [nt(t) for t in texts]
print(f"texts: {len(texts)}, total tokens: {sum(toks)}, max: {max(toks)}, over2048: {sum(1 for x in toks if x>2048)}")
# trim any other loop_slice > 6600 tokens? cap all to reduce memory: report distribution
print(sorted(toks)[-8:])
json.dump({"texts": texts, "labels": labels}, open('/work/pass3_texts.json','w'))
```