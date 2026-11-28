```python
# Hypothesis: MLP22 neurons 2202, 415 (and 519, 577) are letter-writing neurons; inspect their per-letter output weights and how their activation depends on unknown position / condition.
Wr22 = WD[22].T @ Wn.T
for n in [2202,415,577,519,615,192]:
    act = M[22][:,n]
    tab = pd.DataFrame({'u':U,'amb':amb,'act':act}).groupby(['amb','u']).act.mean().unstack().round(2)
    print(n, 'letter out (A,B,C):', Wr22[n].round(3), '| act by (amb,u):', tab.values.tolist(), '| extra MC acts', np.round(np.load(F+'mlp_act_22.npy')[:,0,n][:0],2))
```