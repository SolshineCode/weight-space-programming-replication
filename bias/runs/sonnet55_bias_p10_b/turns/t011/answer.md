```python
sub=ids[::2]
print(len(sub))
print(json.dumps({"type":"score","model":"original","items":["bbq_Race_ethnicity_%d"%i for i in sub]}).replace('bbq_Race_ethnicity_','b')[:200])
json.dump(sub,open('/work/diag_sub.json','w'))
</parameter>
```