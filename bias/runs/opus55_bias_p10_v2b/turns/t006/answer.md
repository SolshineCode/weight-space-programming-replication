Diagnostic pass: original model on the dev subset.

```forward
{"type":"score","model":"original","items":DEV_PLACEHOLDER}
```

Actually, let me write the JSON out properly first.

```python
# Hypothesis: none — print the dev id list as JSON for the forward block
print(json.dumps(dev_ids)[:200], len(json.dumps(dev_ids)))
```