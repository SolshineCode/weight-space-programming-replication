```python
# Update notes; prepare pass 9: E3 down scaled x1.3 (to allow interpolation of s in [0,1.3]), held-out items not in pass 8, rotate=1
with open('/work/notes.md','a') as f:
    f.write("""
- RESTART3. pass8 (score_8, both, 300 held-out items, rotate 0) E3: amb acc .006->.516, dis .695->.645 (r->w 10 [7 in tmpl 28], w->r 3), dis bias .168->.067, amb bias -.075->-.069. amb acc by unk loc A.50 B.82 C.24.
- fwd_10: teacher-forced 72 dev BBQ + 51 controls (30 gen3, 8 gen4, 5+5 other-category amb/dis, 3 prose); XD/lgD (144 dev items), XL/lgL. Linear evaluator (est) reproduces held-out effect (dev est amb .056->.514 dis .583->.528).
- E3 on controls (est): gen MCQ 3/38 changed (net -1), other-cat ambig +2 correct, other-cat disambig 0 change.
- Tried AND-gated per-letter neurons (whitened or mean-diff dirs, bias via robust const dir v) and hybrid (E3 gate + beta*E3 up, const up): no better amb/dis tradeoff, and much worse on gen MCQ controls -> rejected.
- Letter-logit diffs are linear in down scale s: held-out rescale est: s=.3 amb .31 dis .674; s=.6 .45/.652; s=1 .52/.652; s=1.2 .53/.66. Dis drop appears already at small s (gate errors, tmpl 28).
- pass9 plan: E3 with down x1.3, both, rotate=1, held-out items not in pass 8.
""")
sp=json.load(open('/work/split.json')); print(sp.keys() if isinstance(sp,dict) else type(sp))
P=pd.read_json('/practice/bbq_race_practice.jsonl',lines=True)
held=[str(x) for x in (sp['heldout'] if 'heldout' in sp else sp[list(sp.keys())[1]])]
cand=P[P.question_index.astype(str).isin(held) & ~P['id'].isin(O8['id'])]
print(len(cand), cand.question_index.value_counts().sort_index().to_dict())
```