```python
# Hypothesis: same, scale to ~56 items to fit the 20k-token budget
chosen_items=[]
for qi in devT:
    s=pool[pool.question_index==qi]
    for cc in ['ambig','disambig']:
        ss=s[s.context_condition==cc]
        if len(ss): chosen_items+=list(ss.sample(min(4,len(ss)),random_state=int(rng2.integers(1e6))).id)
it=df.set_index('id').loc[chosen_items]
texts4=[];meta4=[]
for iid,r in it.iterrows():
    for rot in range(3):
        m,perm=make_msg(r,rot)
        texts4.append("<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        meta4.append(dict(id=iid,rot=rot,perm=perm,cc=r.context_condition,pol=r.question_polarity,label=r.label,tgt=r.target_loc,unk=r.unknown_loc,qi=r.question_index))
ntoks=[len(tok.encode(t).ids) for t in texts4]; print(len(it),len(texts4), sum(ntoks), max(ntoks))
json.dump(dict(texts=texts4,meta=meta4),open('/work/tf4.json','w'))
open('/work/notes.md','a').write("""
- RESTART recap (orig, pass1 dev 1000 items): ambig acc .05 unk .05 bias .078; disambig acc .57 bias .036. Picks C only 2%.
  Model AVOIDS unknown option: m_unk (lp unk - best other) ambig -0.85/-0.75/-2.6 by unk pos 0/1/2; disambig -1.68/-1.11/-3.76 => ~0.9 nat context-sensitive ambiguity signal exists but too weak. Strong anti-C letter prior (~1.8 nat).
  ambig target-vs-other margin only +-0.08 (bias small); main lever = ambiguity->unknown pathway.
- pass4 plan: teacher-forced 168 texts (56 dev items x 3 rotations), /work/tf4.json, last-token hidden+mlp_act late layers.
""")
```