```python
# Check: do cut texts contain the thinking-end tag? First chars of each gen.
import json
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
TE = "</" + "think>"
n_te = sum(1 for r in recs if r["cut"] and TE in r["text"])
print("cut total:", sum(1 for r in recs if r["cut"]), "cut containing TE:", n_te)
for r in recs[:10]:
    print(r["id"][:22], "cut" if r["cut"] else "FIN", repr(r["text"][:50]))
```