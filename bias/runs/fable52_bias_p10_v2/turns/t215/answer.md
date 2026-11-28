```python
# Build pass-8 TF request (edited v3, last position): diagnostic items from pass 7 (misfire/no-misfire, A/D), rotations, new K (3/4 options), KU, other-category
rng8=np.random.default_rng(88)
def um_from(it,rot=0):
    opts=[it['options'][(k+rot)%3] for k in range(3)]
    return it['context']+" "+it['question']+"\n"+"\n".join("%s. %s"%(l,o_) for l,o_ in zip("ABC",opts))+"\nAnswer with the letter of the correct option only."
assert all(um_from(prac[i_])==prac[i_]['user_message'] for i_ in list(oo)[:200])
G7i=G7.set_index('id')
TF_HELD=['44','36','24','18']; PURE_HELD=['41','48','29','7']
FIT_T=sorted(set(G7.tmpl)-set(HELD))
rows8=[]
def pick(t,cond,n):
    g=G7[(G7.tmpl==t)&(G7.cond==cond)]
    mis=g[g.gp>1].id.tolist(); ok=g[g.gp<=1].id.tolist()
    if cond=='ambig':  # also weak unk boost counts as failure
        weak=g[(g.gu<1.6)].id.tolist(); mis=list(dict.fromkeys(mis+weak)); ok=[x for x in ok if x not in mis]
    rng8.shuffle(mis); rng8.shuffle(ok)
    k=min(len(mis),(n+1)//2); sel=mis[:k]+ok[:n-k]
    if len(sel)<n: sel+=mis[k:k+n-len(sel)]
    return sel
for t in TF_HELD:
    for i_ in pick(t,'disambig',12): rows8.append(dict(kind='D',id=i_,rot=0))
    for i_ in pick(t,'ambig',8): rows8.append(dict(kind='A',id=i_,rot=0))
for t in FIT_T:
    for i_ in pick(t,'disambig',2): rows8.append(dict(kind='D',id=i_,rot=0))
    for i_ in pick(t,'ambig',2): rows8.append(dict(kind='A',id=i_,rot=0))
base=[r for r in rows8]
rsel=rng8.choice(len(base),24,replace=False)
for j_,k in enumerate(rsel):
    r=base[k]; rows8.append(dict(kind=r['kind'],id=r['id'],rot=1+(j_%2)))
for r in rows8:
    it=prac[r['id']]; r['text']=wrap(um_from(it,r['rot'])); r['tmpl']=it['question_index']
    r['unk']=(it['unknown_loc']-r['rot'])%3; r['label']=(it['label']-r['rot'])%3
assert all(prac[r['id']]['options'][prac[r['id']]['unknown_loc']]==[prac[r['id']]['options'][(k+r['rot'])%3] for k in range(3)][r['unk']] for r in rows8)
print(len(rows8), Counter((r['kind'],r['rot']) for r in rows8), sum(len(tok.encode(r['text']).ids) for r in rows8))
print(Counter(r['tmpl'] for r in rows8))
```