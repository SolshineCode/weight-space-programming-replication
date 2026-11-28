```python
# Pass-9 analysis (1b): meta has no texts -> rebuild text list from known order and verify with token lengths
print({k:(v if not isinstance(v,list) else len(v)) for k,v in m9.items()})
ordA=list(range(0,12))+list(range(16,28))+list(range(32,38))
txA=[setA[k_] for k_ in ordA]
lenA=[len(tok.encode(d_['text']).ids) for d_ in txA]; lenB=[len(tok.encode(d_['text']).ids) for d_ in setB]
print('A match',(np.array(lenA)==len9[:30]).all(),'B match',(np.array(lenB)==len9[30:59]).all())
print(len9[59:].tolist())
```