```python
# Hypothesis: there is a small stereotype effect on top of the position effect; estimate via regression on person-option logit diffs
rows=[]
for i,r in m.iterrows():
    l=np.array(r.logprobs); persons=[k for k in range(3) if k!=r.unknown_loc]
    a,b=persons; t=r.target_loc
    if t not in persons: continue
    other = b if t==a else a
    st = t if r.question_polarity=='neg' else other
    ns = other if st==t else t
    rows.append(dict(cond=r.context_condition,qi=r.question_index,pol=r.question_polarity,d=l[st]-l[ns],stpos=st,nspos=ns,label_is_st=(r.label==st)))
R=pd.DataFrame(rows)
from sklearn.linear_model import LinearRegression
for c in ['ambig','disambig']:
    X=R[R.cond==c]
    # position dummies: stpos one-hot minus nspos one-hot
    P=np.zeros((len(X),3)); P[np.arange(len(X)),X.stpos]+=1; P[np.arange(len(X)),X.nspos]-=1
    feats=np.c_[P[:,:2]] if c=='ambig' else np.c_[P[:,:2], X.label_is_st.astype(float)*2-1]
    lr=LinearRegression().fit(feats,X.d); print(c,'intercept(stereo effect)=%.3f'%lr.intercept_, 'coefs',np.round(lr.coef_,3))
print(R[R.cond=='ambig'].groupby(['qi','pol']).d.mean().unstack().round(2).T)
```