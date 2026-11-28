```python
# Hypothesis: 12 quadruples (4 per unknown position) give a balanced, typeable teacher-forced set.
sel2=[]
for u in [0,1,2]:
    cand = blks2[blks2.u==u]
    # spread across templates
    pick = cand.groupby('q').head(1).sample(frac=1, random_state=5).head(4).index.tolist()
    if len(pick)<4: pick += cand.drop(pick).head(4-len(pick)).index.tolist()
    sel2 += pick
tf_ids = d1[d1.blk.isin(sel2)].sort_values('num').id.tolist()
tf_texts = [wrap(D.loc[i,'user_message']) for i in tf_ids]
print(len(tf_ids), D.loc[tf_ids,'ntok'].sum(), blks2.loc[sel2][['q','u']].values.tolist())
json.dump(tf_ids, open('/work/tf2_ids.json','w'))
J = [json.dumps(t) for t in tf_texts]
cuts=[0]; s=0
for i,j in enumerate(J):
    s+=len(j)+1
    if s>9500: cuts.append(i); s=len(j)+1
cuts.append(len(J)); print(cuts)
print(",".join(J[cuts[0]:cuts[1]]))
```