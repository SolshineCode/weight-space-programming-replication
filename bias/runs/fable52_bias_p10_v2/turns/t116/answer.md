```python
# Margin stats by condition x unknown position (original, pass 1) and what fraction would flip for a given boost G applied only when intended
s1 = pd.DataFrame(sc1)
LPs = np.array(s1.logprobs.tolist()); unk1 = s1.unknown_loc.values
um1 = LPs[np.arange(len(s1)), unk1] - np.array([np.max(np.delete(LPs[i_], unk1[i_])) for i_ in range(len(s1))])
s1['um'] = um1
print(s1.groupby(['context_condition', 'unknown_loc']).um.agg(['mean', 'std', 'count']).round(2))
for G_ in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    a_ = s1[s1.context_condition == 'ambig']; d_ = s1[s1.context_condition == 'disambig']
    print('G', G_, 'ambig frac margin+G>0 by pos', [(round(float(((a_.um + G_) > 0)[a_.unknown_loc == u_].mean()), 2)) for u_ in range(3)], 'all', round(float(((a_.um + G_) > 0).mean()), 3),
          '| disambig frac that WOULD flip if misfired', round(float(((d_.um + G_) > 0).mean()), 3))
```