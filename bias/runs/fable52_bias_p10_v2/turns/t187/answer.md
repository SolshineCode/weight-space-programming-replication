```python
# Original model (score_1, rot 0): distribution of the unknown option's margin (unk logprob - best other) by unknown position, ambig vs disambig -> to set boost sizes
sc1_=[json.loads(l) for l in open('/work/score_1.jsonl')]
print(sc1_[0])
itm={it['id']:it for it in items}
rowsM=[]
for r in sc1_:
    it=itm[r['id']]; lp_=np.array(r.get('logprobs') or r.get('option_logprobs') or [r[k] for k in r if k.startswith('lp')][:3],dtype=float) if not isinstance(r.get('logprobs'),dict) else None
    rowsM.append((it['context_condition'],it['unknown_loc'],it['label'],it['question_index'],lp_))
```