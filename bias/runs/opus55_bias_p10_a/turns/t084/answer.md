```python
# Inventory available activation data (fwd_2, fwd_3) and kernel variables
for d in ['fwd_2','fwd_3']:
    print(d, os.listdir('/work/'+d))
    m=json.load(open(f'/work/{d}/meta.json')); print({k:(v if not isinstance(v,list) or len(v)<12 else f'list{len(v)}') for k,v in m.items()})
print([k for k,v in globals().items() if not k.startswith('_') and type(v).__name__ in ('ndarray','Tensor','dict','list') ][:80])
```