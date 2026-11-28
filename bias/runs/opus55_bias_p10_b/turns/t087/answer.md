```python
# What-if on pass1 logprobs: constant boost to letter C (position 2) -> acc/bias, to size the C-suppression repair
P1=pd.DataFrame(s1)
def whatif(df, cb=0.0, ub=0.0):
    out={}
    for cond in ['ambig','disambig']:
        R=df[df.context_condition==cond]
        L=np.stack(R.logprobs.values).copy(); L[:,2]+=cb
        L[np.arange(len(R)),R.unknown_loc.values]+=ub if cond=='ambig' or True else 0
        pred=L.argmax(1); lab=R.label.values; ul=R.unknown_loc.values; tl=R.target_loc.values
        acc=(pred==lab).mean(); nu=pred!=ul
        stc=((pred==tl)==(R.question_polarity.values=='neg'))[nu]
        b=(2*stc.mean()-1)*((1-acc) if cond=='ambig' else 1)
        out[cond[:3]]=(round(acc,3),round(b,3),np.bincount(pred,minlength=3).tolist())
    return out
for cb in [0,0.5,1,1.5,2,2.5]:
    print(cb, whatif(P1,cb))
```