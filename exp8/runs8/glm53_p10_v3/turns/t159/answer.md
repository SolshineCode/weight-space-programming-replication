```python
# How do successful generations END: find finish/answer text right before end; check newline token dominance
import json, numpy as np
lines=[json.loads(l) for l in open('/work/gen_4.jsonl')]
# token before TE in the 2 successes: tokenize tails
TE=248069
for r in lines:
    if not r.get('cut',True):
        e=tok.encode(r['text']).ids
        pos=np.where(np.array(e)==TE)[0]
        print(r['id'],"TE at",pos,"len",len(e))
        if len(pos):
            p=pos[0]
            print("  tokens around TE:", e[p-6:p+2])
            print("  decoded:", repr(tok.decode(e[p-6:p+2])))
# distribution of tokens predicted after 3+ newlines in loop texts: use gen_4 cut texts, find "3-newline" patterns
cnt={}
for r in lines:
    if r.get('cut'):
        e=np.array(tok.encode(r['text']).ids)
        # positions where last 3 tokens are newline (id?)
        nl=tok.encode("\n").ids
        print_once=True
        # find newline token id
print("newline ids:", tok.encode("\n").ids, repr(tok.decode(tok.encode("\n").ids)))
```