```python
# Print compact JSON for the forward request to copy exactly
import json
ids = json.load(open('/work/diag_ids.json'))
req = {"type": "generate", "model": "original", "problems": ids, "n": 1, "max_tokens": 16384}
print(json.dumps(req))
```
</!-->