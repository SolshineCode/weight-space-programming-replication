```python
# Exact-ish rescaling on held-out pass-8 items: letter logit differences are linear in the down-column scale s
def scaled_stats(s, Cboost=1.0):
    rows=[]
    for df_o,df_e in [(O8,E8)]:
        lo=np.array(df_o.logprobs.tolist()); le_=np.array(df_e.logprobs.tolist())
        dlt=le_-lo; dlt=dlt-dlt.mean(1,keepdims=True)
        new=lo+s*dlt
        p=new.argmax(1)
    d=df_o.copy(); d['pred']=p
    return stats(d)
for s in [0.3,0.5,0.6,0.7,0.8,1.0,1.2]:
    print(s, scaled_stats(s))
```