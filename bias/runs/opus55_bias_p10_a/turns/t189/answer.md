```python
# Interpolate letter-logit change over s (pass 9 was s=1.3): choose strength; per-template dis changes
O11=load_rows('/work/score_11_original.jsonl'); E11=load_rows('/work/score_11_edited.jsonl')
assert (O11.id.values==E11.id.values).all()
def scaled(Od,Ed,f):
    lo=np.array(Od.logprobs.tolist()); le_=np.array(Ed.logprobs.tolist()); dl_=le_-lo; dl_-=dl_.mean(1,keepdims=True)
    d=Od.copy(); d['pred']=(lo+f*dl_).argmax(1); return stats(d)
print('check s=1.3', stats(E11))
for s in [0.5,0.7,0.8,1.0,1.15,1.3]:
    print(s, 'rot1', scaled(O11,E11,s/1.3), ' rot0', scaled(O8,E8,s))
od=O11[O11.context_condition=='disambig']; ed=E11[E11.context_condition=='disambig']
ch=pd.DataFrame({'q':od.question_index.values,'r2w':((od.pred==od.label)&(ed.pred!=ed.label)).values,'w2r':((od.pred!=od.label)&(ed.pred==ed.label)).values})
print(ch.groupby('q')[['r2w','w2r']].sum().T.to_string())
```