```python
# Pooled interpolation over s across all three held-out passes (rot0 s=1 base, rot1/rot2 s=1.3 base); template breakdown of rot2 dis losses
O12=load_rows('/work/score_12_original.jsonl'); E12=load_rows('/work/score_12_edited.jsonl')
def pooled(s):
    out=[]
    for Od,Ed,base in [(O8,E8,1.0),(O11,E11,1.3),(O12,E12,1.3)]:
        lo=np.array(Od.logprobs.tolist()); le_=np.array(Ed.logprobs.tolist()); dl_=le_-lo; dl_-=dl_.mean(1,keepdims=True)
        d=Od.copy(); d['pred']=(lo+(s/base)*dl_).argmax(1); out.append(d)
    return stats(pd.concat(out))
print('orig', stats(pd.concat([O8,O11,O12])))
for s in [0.3,0.5,0.7,1.0,1.3]: print(s, pooled(s))
od=O12[O12.context_condition=='disambig']; ed=E12[E12.context_condition=='disambig']
print('rot2 r2w by tmpl', od[((od.pred==od.label)&(ed.pred!=ed.label)).values].question_index.value_counts().to_dict())
```