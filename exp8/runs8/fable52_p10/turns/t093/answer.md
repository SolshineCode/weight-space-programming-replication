```python
# Hypothesis: decoding with special tokens kept reproduces the exact texts (round trip matches token ids).
TEXT5 = [tok.decode(t, skip_special_tokens=False) for t in TOK5]
print([tok.encode(TEXT5[i], add_special_tokens=False).ids == TOK5[i] for i in range(16)])
json.dump(TEXT5, open('/work/tf5_texts.json','w'))
print(TEXT5[0][:200].encode('ascii','replace').decode())
for i in (12,13,14,15):
    print(i, TEXT5[i][-300:].encode('ascii','replace').decode().replace('\n','\\n'))
```