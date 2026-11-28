```python
# Find the chat template so teacher-forced texts match the eval format; check successful gen starts
import os, json
print(os.listdir("/model"))
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
fin = [r for r in recs if not r["cut"]]
for f in fin:
    print("FIN", f["id"], repr(f["text"][:70]), "| TE idx", f["text"].find("</"+"think>"))
```