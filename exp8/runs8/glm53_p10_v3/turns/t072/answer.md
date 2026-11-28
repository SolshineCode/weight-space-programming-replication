```python
# Verify the trimmed announcecut texts kept the announce phrase + TE junction intact (show junctions), then run teacher-forced pass with topk=50
import json
d = json.load(open('/work/pass5_texts.json'))
texts, labels = d['texts'], d['labels']
TE = tok.decode([248069])
shown = 0
for t, l in zip(texts, labels):
    if l[0] == 'announcecut' and shown < 4:
        j = t.find(TE)
        print(f"[{l[1]}] ...{repr(t[j-120:j+80])}")
        shown += 1
```