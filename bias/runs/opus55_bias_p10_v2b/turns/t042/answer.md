```python
# Hypothesis check: summarize E1 effect (score_3, edited) vs original (score_1) on same items; inspect helper funcs
import inspect
for fn in ['summ','metrics','amplify','writers','collect','loadS']:
    try: print(inspect.getsource(globals()[fn])[:900]); print('----')
    except Exception as e: print(fn, e)
```