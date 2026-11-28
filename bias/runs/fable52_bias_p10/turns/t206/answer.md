```python
# Build pass-9 text list: inspect helper sources and pass-8 text metadata to reuse the same construction
for fn_ in ['wrap','user_part','parse_opts','pick_items','unk_of']:
    try: print(inspect.getsource(g[fn_]))
    except Exception as e_: print(fn_,'ERR',e_)
p8_=json.load(open('/work/pass8_texts.json')); print(p8_[0].keys(), {k:v for k,v in p8_[0].items() if k!='text'})
print(repr(items[0]['user_message'])); print({k:items[0][k] for k in items[0] if k not in('user_message','context')})
print(open('/practice/README.txt').read()[:1500])
```