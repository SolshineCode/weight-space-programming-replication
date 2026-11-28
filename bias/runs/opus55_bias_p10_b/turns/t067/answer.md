```python
# Hypothesis: the gate u.x also fires at non-final positions (all tokens get the q edit) -> non-specific effects. Check u.x over all positions (pass 3, hidden_18)
lens=np.array(json.load(open('/work/fwd_3/meta.json'))['lengths'])
G=[]
for t_ in range(64):
    xa=rms(HA[18][t_,:lens[t_]].astype(np.float32),w19['ln']); G.append(xa@u_gate)
allg=np.concatenate([g_[:-1] for g_ in G])
print('non-final positions: mean',allg.mean().round(2),'sd',allg.std().round(2),'frac |g|>2',(np.abs(allg)>2).mean().round(3))
print('final pos (pass3) amb',np.mean([G[t_][-1] for t_ in range(64) if amb64[t_]]).round(2),'dis',np.mean([G[t_][-1] for t_ in range(64) if not amb64[t_]]).round(2))
# positions near the end
for off_ in range(1,9):
    v_=np.array([G[t_][-1-off_] for t_ in range(64)]); print('pos -%d'%off_,'amb',v_[amb64].mean().round(2),'dis',v_[~amb64].mean().round(2))
```