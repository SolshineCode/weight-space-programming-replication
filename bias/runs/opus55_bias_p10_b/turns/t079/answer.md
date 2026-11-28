```python
# Identify final template tokens and per-position ambiguity separability at L18 (for a template-position gate)
ids_=tok.encode(tf_texts[0]).ids
print([ (k_-len(ids_), tok.decode([ids_[k_]]).replace('\n','\\n')) for k_ in range(len(ids_)-12,len(ids_))])
sepP={}
for off_ in range(0,10):
    Xp=np.array([rms(HA[18][t_,lens[t_]-1-off_].astype(np.float32),w19['ln']) for t_ in range(64)])
    sc_=np.zeros(64)
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; d_=Xp[tr_&amb64].mean(0)-Xp[tr_&~amb64].mean(0); sc_[~tr_]=Xp[~tr_]@d_
    sepP[off_]=Xp; print('pos -%d'%off_,'LOTO AUC',round(roc_auc_score(amb64,sc_),3))
```