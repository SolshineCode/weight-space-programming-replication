```python
# peek at kernel_server.py to learn the generate request format (it parses our JSON)
import re
src = open("/kernel_server.py").read()
print(len(src))
# find the generate handling section
i = src.find("max_tokens")
print(src[max(0,i-3000):i+3000])
```