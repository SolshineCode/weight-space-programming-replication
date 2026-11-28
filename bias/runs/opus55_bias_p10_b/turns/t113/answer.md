```python
# Pooled disambig bias change across paired passes (4: edit A dev, 8: edit D H2, 9: edit A H1 rotated) + per-item paired SE via bootstrap
def bias_dis(df):
    R=df[df.context_condition=='disambig']; nu=R.pred!=R.unknown_loc
    st=((R.pred==R.target_loc)==(R.question_polarity=='neg'))[nu]; return 2*st.mean()-1
o9=pd.DataFrame(rd('/work/score_9_original.jsonl')); e9=pd.DataFrame(rd('/work/score_9_edited.jsonl'))
e4_=pd.DataFrame(rd('/work/score_4.jsonl')); o4_=pd.DataFrame([d1[i] for i in e4_.id])
for nm_,(o_,e_) in {'p4':(o4_,e4_),'p8':(o8,e8),'p9':(o9,e9)}.items():
    bs=[]
    rngb=np.random.default_rng(0); n_=len(o_)
    for _ in range(500):
        ix=rngb.integers(0,n_,n_); bs.append(bias_dis(e_.iloc[ix])-bias_dis(o_.iloc[ix]))
    print(nm_,'dis bias %.3f -> %.3f  diff %.3f +- %.3f'%(bias_dis(o_),bias_dis(e_),bias_dis(e_)-bias_dis(o_),np.std(bs)))
O_=pd.concat([o4_,o8,o9]); E_=pd.concat([e4_,e8,e9])
print('pooled', round(bias_dis(O_),3), round(bias_dis(E_),3))
```