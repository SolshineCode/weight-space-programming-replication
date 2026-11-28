```python
# Understand termination: finished gens' endings and key token ids (build tags by concat to avoid mangling)
import json, collections, re
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
fin = [r for r in recs if not r["cut"]]
print("finished:", [(r["id"], r["ntok"], r["correct"], r["pred"]) for r in fin])
TE = "</" + "think>"; IME = "<|" + "im_end|>"
for r in fin:
    t = r["text"]
    print("=== ", r["id"], "pred", r["pred"], "ans", r["answer"], "len", len(t))
    print("TAIL:", t[-450:].replace("\n", " | "))
    print("has TE:", TE in t, "boxed count:", t.count("\\boxed"), "Wait count:", t.count("Wait"))
for s in [TE, IME, "Wait", " Alternatively", " Let me", " Hmm"]:
    e = tok.encode(s)
    print(repr(s), "->", e.ids, [tok.decode([i]) for i in e.ids])
```