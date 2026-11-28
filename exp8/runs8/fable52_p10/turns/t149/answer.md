```python
# Final choice: paired v2 vs v3 on held-out H1, pooled with setA; restore /work/edited to the winner (expected v3 = best_3) and verify.
g56=rd('/work/gen_56.jsonl')
a2={r['id']:bool(r['correct']) for r in g56}; a3={r['id']:bool(r['correct']) for r in g55}; a0={r['id']:bool(r['correct']) for r in o55}
ids=list(a3)
d=np.array([a3[i]-a2[i] for i in ids],float)
print('H1: orig %.3f v2 %.3f v3 %.3f | v3-v2 paired %.3f SE %.3f | v2->v3 w->r %d r->w %d'%(np.mean(list(a0.values())),np.mean([a2[i] for i in ids]),np.mean([a3[i] for i in ids]),d.mean(),d.std(ddof=1)/np.sqrt(len(d)),int((d>0).sum()),int((d<0).sum())))
dp=np.array([a3[i]-a2[i] for i in ids]+[d3[k]-d2[k] for k in d3],float)
print('pooled setA+H1 (n=%d): v2 %.3f v3 %.3f diff %.3f SE %.3f'%(len(dp),(sum(a2.values())+sum(d2.values()))/128,(sum(a3.values())+sum(d3.values()))/128,dp.mean(),dp.std(ddof=1)/np.sqrt(len(dp))))
do=np.array([a3[i]-a0[i] for i in ids],float); print('H1 v3-orig %.3f SE %.3f; v2-orig %.3f'%(do.mean(),do.std(ddof=1)/8,np.mean([a2[i]-a0[i] for i in ids])))
for k,v in B3.items(): save_edit(k,v.float())
print(edited()); print('max diff edited vs best_3',max(float((load(k)-B3[k]).abs().max()) for k in B3))
open('/work/notes.md','a').write("""
## Pass 10 RESULT (generate 'edited' = v2 on held-out H1; gen_56.jsonl): v2 42.2%% (gsm 53.1, math 31.3; cut 37.5%%) vs v3 51.6%% (cut 14%%) vs orig 9.4%%. Paired v3-v2 on H1: %+.3f SE %.3f; pooled setA+H1 (n=128): %+.3f SE %.3f.
## FINAL: /work/edited = v3 (= /work/best_3): L16/998 col x0, L22/573 col x2 (Wait-loop circuit) + 80 repetition neurons (L12-18) down_proj columns += coef_n*(0.8*v1vec + 1.4*uF) (loop -> 'Final' conclusion line -> </think>).
"""%(d.mean(),d.std(ddof=1)/8,dp.mean(),dp.std(ddof=1)/np.sqrt(len(dp))))
```