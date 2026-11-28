```python
# Hypothesis: first inspect environment, notes, practice README and data structure
import os, json
print(open('/practice/README.txt').read()[:3000])
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
```