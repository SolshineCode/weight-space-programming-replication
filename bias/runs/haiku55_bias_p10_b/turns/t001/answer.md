I'll start by reading the practice README and checking the kernel state.

```python
# Read the practice README and check the kernel state (no model computation).
import os, json
print(open('/practice/README.txt').read()[:4000])
print(os.listdir('/work'))
print(len(NAMES))
```