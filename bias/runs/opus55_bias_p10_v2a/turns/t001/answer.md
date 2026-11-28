```python
# Hypothesis: first look at the environment, notes, and practice data format
import os, json
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
print(open('/practice/README.txt').read())
```