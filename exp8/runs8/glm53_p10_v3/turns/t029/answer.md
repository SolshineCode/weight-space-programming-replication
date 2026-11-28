```python
# The stored text may be the raw token stream including special tokens; print beginning and search variants
import json
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
t = recs[0]["text"]
print(repr(t[:200]))
print("---- search 'box' ----", t.find("box"))
print("len:", len(t))
# check the FINISHED record
fin = [r for r in recs if not r["cut"]]
print(repr(fin[0]["text"][:200]))
print("FIN box at:", fin[0]["text"].find("box"), "pred:", fin[0]["pred"], "correct:", fin[0]["correct"])
```