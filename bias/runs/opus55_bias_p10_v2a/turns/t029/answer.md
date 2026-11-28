```python
# Hypothesis: print the 48 texts for the all-positions pass
json.dump(pick, open('/work/p4_ids.json','w'))
W4=[json.dumps(wrap(dfi.loc[i,'user_message'])) for i in pick]
print(sum(len(w) for w in W4))
print(",".join(W4[:24]))
```