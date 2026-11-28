```python
# Inspect pass5/pass6 text definitions and NEGloop structure to recall the loop-neuron analysis
import json, numpy as np

for f in ['pass5_texts.json', 'pass5_request.json', 'pass5_inline.json', 'pass6_texts.json', 'pass6_texts_a.json', 'pass3_texts.json']:
    try:
        d = json.load(open(f'/work/{f}'))
        print('===', f, type(d).__name__)
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, str):
                    print(' ', k, 'str len', len(v), repr(v[:120]))
                elif isinstance(v, list):
                    print(' ', k, 'list len', len(v), [ (len(x) if isinstance(x,str) else type(x).__name__) for x in v[:12] ])
                else:
                    print(' ', k, type(v).__name__)
        elif isinstance(d, list):
            for i, x in enumerate(d[:12]):
                print(' ', i, repr(x[:120]) if isinstance(x, str) else type(x).__name__)
    except Exception as e:
        print('===', f, 'ERR', e)

NEGloop = globals()['NEGloop']
print('T7 len', len(NEGloop['T7']), 'first', NEGloop['T7'][:10])
print('T8 len', len(NEGloop['T8']), 'first', NEGloop['T8'][:10])
A_loop = globals()['A_loop']
print('A_loop stats: mean', float(A_loop.mean()), 'max', float(A_loop.max()))
```