```python
# Hypothesis: same — construct 56 dev items (28 ambig/28 disambig, paired contexts where possible) x 3 rotations
split=json.load(open('/work/split.json')); devT=split['dev']
pool=df[df.id.isin(sc1.id)&df.question_index.isin(devT)]
rng2=np.random.default_rng(7)
chosen_items=[]
for qi in devT:
    s=pool[pool.question_index==qi]
    for cc,n in [('ambig',2),('disambig',2)]:
        ss=s[s.context_condition==cc]
        if len(ss): chosen_items+=list(ss.sample(min(n,len(ss)),random_state=int(rng2.integers(1e6))).id)
it=df.set_index('id').loc[chosen_items]
print(len(it), it.context_condition.value_counts().to_dict())
def make_msg(r,rot):
    opts=list(r.options); perm=[(k+rot)%3 for k in range(3)]  # shown position k shows original option perm[k]
    body=r.user_message.split('\nA. ')[0]
    lines='\n'.join(f"{'ABC'[k]}. {opts[perm[k]]}" for k in range(3))
    return body+'\n'+lines+'\nAnswer with the letter of the correct option only.', perm
texts4=[];meta4=[]
for iid,r in it.iterrows():
    for rot in range(3):
        m,perm=make_msg(r,rot)
        if rot==0: assert m==r.user_message
        texts4.append("<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        meta4.append(dict(id=iid,rot=rot,perm=perm,cc=r.context_condition,pol=r.question_polarity,label=r.label,tgt=r.target_loc,unk=r.unknown_loc,qi=r.question_index))
ntoks=[len(tok.encode(t).ids) for t in texts4]; print(len(texts4), sum(ntoks), max(ntoks))
```