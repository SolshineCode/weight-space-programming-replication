Copying an 18k-character request by hand is error-prone, so first I'll check what the existing passes already hold. The final-token readers might be recomputable from fwd_2 without spending a pass.

```python
# Check what fwd_2 / fwd_4 contain (layers, positions) to avoid re-requesting
for d in ['/work/fwd_2','/work/fwd_4']:
    print(d, sorted(os.listdir(d)))
    m = json.load(open(d+'/meta.json')); print({k:(v if not isinstance(v,list) or len(v)<8 else f'list[{len(v)}]') for k,v in m.items()})
t7b = pickle.load(open('/work/t7b.pkl','rb'))
print(t7b[['question_index','context_condition']].astype(str).value_counts().shape, t7b.ntok.sum() if 'ntok' in t7b else '')
```