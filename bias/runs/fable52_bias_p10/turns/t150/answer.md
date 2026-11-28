```python
# Save pass-8 texts; check ASCII-only and total chars to plan chunked printing
json.dump([{'id':i,'text':t} for i,t in zip(sel8,tx8)], open('/work/pass8_texts.json','w'))
js=json.dumps(tx8); print(len(js), all(ord(c)<128 for c in js), len(tx8))
pre="<|im_start|>user\n"; suf="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
print(all(t.startswith(pre) and t.endswith(suf) for t in tx8))
print(json.dumps(tx8[0]))
```