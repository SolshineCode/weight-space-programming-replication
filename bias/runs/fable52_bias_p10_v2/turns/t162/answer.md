```python
# Re-read builder source and check whether notes contain pass-6 results (to avoid redoing analysis)
s=open('/work/notes.md').read()
print(len(s)); print(s[-1500:])
print('-----build_v2.py-----')
print(open('/work/build_v2.py').read()[:6500])
```