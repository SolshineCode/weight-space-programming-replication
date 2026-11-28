```python
# Hypothesis: none yet - orient: check notes, existing edits, practice files, tensor names.
import os, json
print(os.path.exists('/work/notes.md') and open('/work/notes.md').read()[:3000])
print(os.listdir('/work'))
print(edited())
print(len(NAMES))
for n in NAMES[:40]:
    print(n, tuple(load_original(n).shape))
```