E5 is clearly worse: ambig accuracy 4.6% → 3.6% (5 wrong→right vs 8 right→wrong), option mass 0.84 → 0.70, letter A 292 → 345, disambig bias 0.027 → 0.104. Rejected. I'll record its per-item pattern, then restore E4 rho=1, the only variant without harm.

```python
# Record E5 per-item pattern, then restore E4 rho=1 as the candidate for the final held-out check
o9, e9 = ld('/work/score_9_original.jsonl'), ld('/work/score_9_edited.jsonl')
DF9=pd.DataFrame([(i,o9[i]['context_condition'],o9[i]['unknown_loc'],marg(e9[i])-marg(o9[i])) for i in o9],columns=['id','cond','uloc','dm'])
print(DF9.groupby(['cond','uloc']).dm.mean().round(2).unstack())
for n in edited(): drop_edit(n)
for f in os.listdir('/work/best_E4r1'):
    save_edit(f[:-4], np.load('/work/best_E4r1/'+f))
chk = build_E4(1.0)
print(edited(), max(float((load(n)-t).abs().max()) for n,t in chk.items()))
with open('/work/notes.md','a') as f:
    f.write("- Pass9 (both, dev 560 rot0) E5 flipped rho=3: ambig 4.6->3.6, mass .84->.70, A 292->345, dis bias .027->.104 -> rejected. Coupling effects dominated by position/letter side effects in both signs.\n- Restored E4 rho=1 (best_E4r1). Pass10 = held templates 40,41 (4680-5079) rotate 1, both.\n")
```