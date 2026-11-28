```python
# Find thinking-end token via added-vocab dict from tokenizer JSON
import json
cfg=json.load(open('/model/tokenizer.json')) if __import__('os').path.exists('/model/tokenizer.json') else None
import os
print(os.listdir('/model'))
```