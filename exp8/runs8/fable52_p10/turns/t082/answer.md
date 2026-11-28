```python
# List remaining kernel variables and find the pass-5 loop texts to reuse in pass 6
ks=[k for k in globals().keys() if not k.startswith('_')]
print(ks[200:])
print(os.listdir('/work/fwd_6')[:20], os.listdir('/work/best_1')[:5], os.listdir('/work/edited'))
```