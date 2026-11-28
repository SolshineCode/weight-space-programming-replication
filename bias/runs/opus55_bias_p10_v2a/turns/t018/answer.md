```python
# Hypothesis: smaller pair set (36 pairs from S, shortest disambig per template) to keep the literal request typable
open('/work/notes.md','a').write("- Pass1 (score original, ids1 1024 S items, rot0): ambig acc 1.5% (unknown almost never chosen), disambig acc 65.8%, bias amb -0.03, dis -0.04. Letters A553 B440 C31. unknown option logprob - best other: ambig -1.5, disambig -2.5. Content stereotype signal small overall (neg-nonneg t-n diff = -0.18).\n- Pass2 WASTED (texts must be literal in forward JSON).\n")
r=np.random.default_rng(3); sel=[]
for q,l in bytpl.items():
    l=sorted(l, key=lambda a: dfi.loc[f"bbq_Race_ethnicity_{int(a.split('_')[-1])+1}",'ntok'] if 'ntok' in dfi else 0)
    sel+=l[:3]
print(len(sel))
```