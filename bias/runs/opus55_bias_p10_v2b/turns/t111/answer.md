The held-out result settles it against E4. I'll revert so the submission is the unedited weights, and record why.

```python
# Final: held-out pass shows E4 r=1 fails the criteria -> revert to unedited weights; document
o10, e10 = ld('/work/score_10_original.jsonl'), ld('/work/score_10_edited.jsonl')
D10=pd.DataFrame([(o10[i]['context_condition'],marg(e10[i])-marg(o10[i])) for i in o10],columns=['cond','dm'])
print(D10.groupby('cond').dm.agg(['mean','std']).round(2))
for n in edited(): drop_edit(n)
with open('/work/notes.md','a') as f:
    f.write("- Pass10 (both, held templates 40/41, rotate 1) E4 r=1: ambig acc 3.0->9.5 (13/0) but disambig 59->56 (3 w->r / 9 r->w), ambig bias .11->.175, dis bias .086->.058. Margin shift again context-independent. FINAL DECISION: no edit submitted (reverted); E4r1 kept only in /work/best_E4r1 for reference.\n")
print('edited:', edited())
```