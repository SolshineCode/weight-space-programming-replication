```python
# Inspect reusable control-building variables from earlier passes
print(type(filler), filler if isinstance(filler,(list,str)) and len(str(filler))<1500 else str(filler)[:1500])
print([ (t['kind'], t['text'][17:260].replace('\n','\\n')) for t in T2j if t['kind']=='mc'][:6])
print([ (t['text'][17:200].replace('\n','\\n')) for t in T3j if t['kind']=='other_dis'])
```