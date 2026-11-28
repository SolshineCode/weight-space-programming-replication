```python
# Build pass-9 request (score both, rot0, same 1024 eval items, sorted) and print chunk 1/3
ids9=['bbq_Race_ethnicity_%d'%n_ for n_ in sorted(nums7)]
req9={"type":"score","model":"both","items":ids9,"rotate":0}
json.dump(req9,open('/work/req9.json','w'))
s9=json.dumps(req9,separators=(',',':')); print(len(s9))
print(s9[:9900])
```