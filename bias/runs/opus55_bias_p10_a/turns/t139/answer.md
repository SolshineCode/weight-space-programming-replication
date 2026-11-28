```python
# Hypothesis: print ids in two chunks under the output limit (chunk 1: 0-299)
print(','.join('"%s"'%i for i in ids7[:300]))
```