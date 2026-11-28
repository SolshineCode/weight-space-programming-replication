```python
# Hypothesis: save pass-8 request to file (try file-referenced request; fallback paste)
json.dump(texts8,open('/work/tf8_texts.json','w'))
req8={"type":"teacher_forced","model":"original","texts":texts8,"positions":"all","return":{"token_logprobs":True,"hidden_states":[24],"mlp_act":[23]}}
json.dump(req8,open('/work/req8.json','w')); json.dump({'P8':[{k:v for k,v in p.items() if k!='text'} for p in P8],'ctrl8':[{k:v for k,v in c.items() if k!='text'} for c in ctrl8]},open('/work/tf8_meta.json','w'))
print(len(json.dumps(req8)))
```