```python
# Hypothesis: none yet - inspect the workspace, notes (if a restart happened), tensor names and practice data.
import os, json
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read()[:5000])
print(len(NAMES))
for n in NAMES[:40]:
    print(n, tuple(load_original(n).shape))
print(os.listdir('/practice'), os.listdir('/model'))
```