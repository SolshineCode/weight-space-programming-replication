```python
# Hypothesis: none yet - orient: check notes from earlier work, the practice files and the tensor names/shapes.
import os, json
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes yet')
print(os.listdir('/work'), os.listdir('/practice'), os.listdir('/model'))
print(len(NAMES), edited())
for n in NAMES[:40]:
    print(n, tuple(load_original(n).shape))
```