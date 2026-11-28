```python
# Final pass prep: fresh held-out items (not in pass 8/9), rotate=2, current edit (E3, down x1.3)
used=set(O8.id)|set(O11.id)
c2=P[P.question_index.astype(str).isin(held) & ~P['id'].isin(used)]
sel2=[]
for q,x in c2.groupby('question_index'):
    sel2+=x.groupby('context_condition').head(13).index.map(lambda i: x.loc[i,'id']).tolist()
sel2=sel2[:338]; json.dump(sel2,open('/work/ids12.json','w'))
print(len(sel2), P.set_index('id').loc[sel2].context_condition.value_counts().to_dict())
print(','.join(s.split('_')[-1] for s in sel2))
with open('/work/notes.md','a') as f:
    f.write("- pass9 (score_11, both, rot1, 338 fresh held-out) E3 s=1.3: amb .030->.533, dis .657->.645 (w2r 7 r2w 9; 5 r2w in tmpl 28 = inference-type 'was driving'->'at the wheel'), amb bias -.059->-.006, dis bias .006->0. Interp: s=.7 amb .46 dis .663; s>=.8 dis .645. CHOSEN: E3 s=1.3 (current /work/edited). LM impact: new neurons |act|<.45 at 99% positions, max token dlogit/unit .27 (letters only).\n")
```