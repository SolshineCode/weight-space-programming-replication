```python
# Print compact pieces of the pass-4 BBQ texts (ambig context | disambig extra | question+options) - part 1
pieces = []
for a_r, d_r in sel_pairs:
    assert d_r.context.startswith(a_r.context) and a_r.user_message.startswith(a_r.context) and d_r.user_message.startswith(d_r.context)
    rest_ = a_r.user_message[len(a_r.context):]
    assert d_r.user_message[len(d_r.context):] == rest_
    pieces.append((a_r.context, d_r.context[len(a_r.context):], rest_))
Fmap = [(next(i_ for i_, (a_,d_) in enumerate(sel_pairs) if a_.id==r_['id']), r_['filler']) for r_ in rows4 if r_['kind']=='F']
print('Fmap (pair index, filler index):', Fmap)
for i_, p_ in enumerate(pieces[:17]):
    print(i_, json.dumps(p_))
```