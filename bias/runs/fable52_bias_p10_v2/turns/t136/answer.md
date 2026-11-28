```python
# Find how x_mid23 was estimated before (hidden_24 is post-final-norm); list kernel helper names
print([k for k in cands if any(s in k.lower() for s in ['xm','mid','est','alpha','wfin','norm'])][:80])
import inspect
fs=[k for k in cands if callable(globals()[k]) and getattr(globals()[k],'__module__',None)=='__main__']
print(fs)
```