```python
# Recover what the earlier design functions did (source if available) to avoid redoing work
import inspect
for f in ['design_scores','cv_design','cv_ridge','build','metrics','acc_of','summarize','neuron_dla','contrib_table']:
    try:
        obj=globals()[f]
        if callable(obj):
            print('----',f); print(inspect.getsource(obj)[:1800])
        else:
            print('----',f,type(obj), getattr(obj,'shape',None))
    except Exception as e:
        print('----',f,'ERR',e, type(globals()[f]))
```