The key reader behaves: about +12 on unknown-option content in every position and about -1 on person content. Newlines carry some position trend and letter tokens about +5 regardless. Next I'll check that it stays quiet on all other tokens (context, question, final) at L19's true input. I'll also check how well the query reader separates ambiguous from disambiguated contexts at the true inputs h18/h22 (fwd_2).

```python
# Check KR2 on non-option tokens (would steal attention), and QR2 separation at true layer inputs h18/h22 (fwd_2)
oth=[]
Hn19 = H19.astype(np.float32); Hn19 /= np.sqrt((Hn19**2).mean(-1,keepdims=True)+1e-6)
lens = json.load(open('/work/fwd_4/meta.json'))['lengths']
opt_pos = set(zip(RL.t,RL.p))
for t in range(32):
    for p in range(lens[t]-1):
        if (t,p) not in opt_pos and p>3: oth.append(float(Hn19[t,p]@KR2[19]))
oth=np.array(oth); print('other tokens KR19: mean %.1f  q99 %.1f  max %.1f  n %d  frac>6 %.3f' % (oth.mean(), np.quantile(oth,.99), oth.max(), len(oth), (oth>6).mean()))
for l in [18,22]:
    h = np.load(f'/work/fwd_2/hidden_{l}.npy')[:,0].astype(np.float32); h/=np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)
    pr = h@QR2[l]; cond = TF.context_condition.values
    print(l, 'ambig %.2f+-%.2f  disambig %.2f+-%.2f' % (pr[cond=='ambig'].mean(), pr[cond=='ambig'].std(), pr[cond=='disambig'].mean(), pr[cond=='disambig'].std()), 'corr w ntok %.2f' % np.corrcoef(pr, TF.ntok.values)[0,1] if 'ntok' in TF else '')
```