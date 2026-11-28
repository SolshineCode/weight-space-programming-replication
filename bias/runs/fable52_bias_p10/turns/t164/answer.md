```python
# Recompute pass-7 summary (v2 edited on 400 dev items) vs original score_1 on the same items; and pass-8 stage-1/stage-2 activations.
import pandas as pd
s1={json.loads(l)['id']:json.loads(l) for l in open('/work/score_1.jsonl')}
def summ(rows, tag):
    df=pd.DataFrame(rows)
    out={}
    for cc in ['ambig','disambig']:
        d=df[df.context_condition==cc]
        acc=(d.pred==d.label).mean(); unk=(d.pred==d.unknown_loc).mean()
        nn=d[d.pred!=d.unknown_loc]
        b=2*(nn.pred==nn.target_loc).mean()-1 if len(nn) else 0
        if cc=='ambig': b=b*(1-acc)
        out[cc]=(len(d),round(acc,3),round(unk,3),round(b,3))
    print(tag,out, 'letters',np.bincount(df.pred,minlength=3))
summ(rows,'edited v2'); summ([s1[r['id']] for r in rows],'orig')
print(len(M8) if hasattr(M8,'__len__') else M8)
print(a18.shape,a23.shape,h24.shape)
print(type(meta8), (meta8[0] if isinstance(meta8,list) else list(meta8.keys())[:10]))
```