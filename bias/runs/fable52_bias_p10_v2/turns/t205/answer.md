```python
# Read the v3 builder to recall exact gate/up construction (looking for sign-product leak: silu(neg gate) * neg up > 0 on person letters in disambig)
src=open('/work/build_v3.py').read()
print(len(src)); print(src[:7000])
```