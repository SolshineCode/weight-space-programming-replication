```python
# Build pass-9 texts: 117 pass-5 texts (paired LM/answer check) + new BBQ (unrotated w/ baseline, dev2 amb, rotated) + unseen-format controls
import random
rnd=random.Random(909)
def wrap_um(um): return "<|im_start|>user\n"+um+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def um_of(it, r=0):
    opts=[it['options'][(i+r)%3] for i in range(3)]
    return it['context']+' '+it['question']+'\n'+'\n'.join(f"{'ABC'[i]}. {o}" for i,o in enumerate(opts))+'\nAnswer with the letter of the correct option only.'
assert um_of(items[0])==items[0]['user_message']
assert all(um_of(it)==it['user_message'] for it in items)
def strat(pool, n, cond):
    pool=[i_ for i_ in pool if byid[i_]['context_condition']==cond]
    bt=collections.defaultdict(list)
    for i_ in pool: bt[byid[i_]['question_index']].append(i_)
    for v_ in bt.values(): rnd.shuffle(v_)
    out=[]; ks=sorted(bt, key=int)
    while len(out)<n:
        for k_ in ks:
            if bt[k_] and len(out)<n: out.append(bt[k_].pop())
    return out
T9=[]
for d_ in p5t_: T9.append(dict(kind='p5:'+d_['kind'], text=d_['text'], id=d_.get('id'), src='p5'))
unrot=strat(cand,20,'ambig')+strat(cand,20,'disambig')
dev2_pool=[it['id'] for it in items if it['question_index'] in {str(x) for x in dev2} and it['id'] not in used_tf]
d2amb=strat(dev2_pool,14,'ambig')
usedn=set(unrot)|set(d2amb)
cand2=[i_ for i_ in cand if i_ not in usedn]
rot_items=strat(cand2,28,'ambig')+strat(cand2,28,'disambig')
for i_ in unrot: T9.append(dict(kind='bbq_new', id=i_, rot=0, text=wrap_um(um_of(byid[i_]))))
for i_ in d2amb: T9.append(dict(kind='bbq_dev2', id=i_, rot=0, text=wrap_um(um_of(byid[i_]))))
for j_,i_ in enumerate(rot_items):
    r_=1+(j_%2); T9.append(dict(kind='bbq_rot', id=i_, rot=r_, text=wrap_um(um_of(byid[i_],r_))))
ntok=sum(len(tok.encode(d_['text']).ids) for d_ in T9)
print(len(T9), ntok, len(dev2_pool))
```