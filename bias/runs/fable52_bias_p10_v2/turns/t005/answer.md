```python
# Hypothesis: none - print the id numbers of the diagnostic items so I can write the scoring request.
nums=sorted(int(i.split('_')[-1]) for i in diag_ids)
# print as quad starts (each quad = 4 consecutive ids)
qs=sorted(set(n//4 for n in nums)); print(len(qs)); print(qs)
```