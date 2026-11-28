```python
# Check the error: maybe max_tokens too low or missing required field; test request builder pieces
import json, os
print(os.listdir("/work"))
# check if there's an example request or pod script hints
for f in os.listdir("/work"):
    p = os.path.join("/work", f)
    if os.path.isfile(p) and f.endswith((".py",".txt",".json")):
        print("---", f, os.path.getsize(p))
```