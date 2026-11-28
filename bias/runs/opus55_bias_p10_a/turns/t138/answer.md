```python
# Hypothesis: print request JSON for 600 held-out items (paired scoring)
ids7=ids7[:600]; json.dump(ids7,open('/work/ids7.json','w'))
print(json.dumps({"type":"score","model":"both","items":ids7,"rotate":0}).replace(' ',''))
```