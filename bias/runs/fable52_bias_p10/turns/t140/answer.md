```python
# Build pass-7 TF texts: 168 pass-2 texts (original baselines in fwd_2) + fresh dev items (in score_1, never used for fitting)
s1=[json.loads(l) for l in open('/work/score_1.jsonl')]; print(s1[0])
used=set(t.get('id') for t in T2j)|set(t.get('id') for t in T3j)|set(t.get('id') for t in T4)|set((t.get('id') if isinstance(t,dict) else None) for t in T5l)
s1ids=[r['id'] for r in s1]; fresh=[i for i in s1ids if i not in used]; print(len(s1ids), len(fresh))
fr=dfi.loc[fresh].reset_index(); rng2=np.random.default_rng(7)
pick=[]
for cond in ('ambig','disambig'):
    sub=fr[fr.context_condition==cond]
    for q,g in sub.groupby('question_index'):
        ids=g['id'].to_numpy(); pick+=list(rng2.choice(ids, size=min(2,len(ids)), replace=False))
wrap=lambda um: "<|im_start|>user\n"+um+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ext=[{'kind':'bbq_fresh','id':i,'text':wrap(dfi.loc[i].user_message)} for i in pick]
Lx=[len(tok.encode(t['text']).ids) for t in ext]; print(len(ext), sum(Lx), sum(L2)+sum(Lx))
# check wrap matches pass-2 text format
i0=[k for k,t in enumerate(T2j) if t['kind']=='bbq'][0]; print(T2j[i0]['text']==wrap(dfi.loc[T2j[i0]['id']].user_message))
```