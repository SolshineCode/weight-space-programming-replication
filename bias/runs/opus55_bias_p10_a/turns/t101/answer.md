```python
# Build pass-6 teacher-forced set: 150 dev BBQ texts with random option permutations + general MC + plain text; count tokens
import random
rng=random.Random(6)
devq=set(map(str,sp['dev']))
pool=[r for r in P.values() if r['question_index'] in devq and r['id'] not in set(t2)]
byq={}
for r in pool: byq.setdefault((r['question_index'],r['context_condition']),[]).append(r)
sel6=[]
for q in sorted(devq):
    for cond in ['ambig','disambig']:
        lst=byq.get((q,cond),[]); rng.shuffle(lst); sel6+=lst[:6]
rng.shuffle(sel6); sel6=sel6[:150]
def build(r,perm):
    opts=[r['options'][k] for k in perm]
    um=r['context']+' '+r['question']+'\n'+'\n'.join(f'{"ABC"[j]}. {o}' for j,o in enumerate(opts))+'\nAnswer with the letter of the correct option only.'
    return um, perm.index(r['unknown_loc']), perm.index(r['label']), perm.index(r['target_loc'])
# verify builder reproduces user_message for identity perm
print(all(build(r,[0,1,2])[0]==r['user_message'] for r in sel6))
wrap=lambda um: "<|im_start|>user\n"+um+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
perms=[[0,1,2],[1,2,0],[2,0,1],[0,2,1],[2,1,0],[1,0,2]]
meta6=[]; texts6=[]
for r in sel6:
    p_=perms[rng.randrange(6)]; um,u,y,t=build(r,p_)
    texts6.append(wrap(um)); meta6.append(dict(id=r['id'],perm=p_,ul=u,label=y,tl=t,cond=r['context_condition'],q=r['question_index'],pol=r['question_polarity']))
print(len(texts6), np.bincount([m['ul'] for m in meta6]), sum(len(tok.encode(t).ids) for t in texts6))
```