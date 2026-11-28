```python
# Wait: recs[0] len is 123284 but earlier Counter said 6432?? Recheck: maybe multiple files/lines; list all record ntok/len/finish
import json
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
print(len(recs))
for r in recs[:6]:
    print(r["id"][:22], "ntok", r["ntok"], "len", len(r["text"]), "cut", r["cut"], "finish", r["finish"])
import collections
print(collections.Counter((r["ntok"], r["cut"]) for r in recs))
print("n correct:", sum(r["correct"] for r in recs))
```