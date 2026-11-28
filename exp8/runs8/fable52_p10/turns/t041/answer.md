```python
# Hypothesis: edit v1 works (+36pt paired); remaining 28/64 cut-offs in edited model have a different loop driver (substitute line-starts like ' Is', ' Let', ' So' or verbatim loops). Record notes, back up, and diagnose.
import json, shutil, os, re, collections
if not os.path.exists('/work/best_1'):
    shutil.copytree('/work/edited', '/work/best_1')
with open('/work/notes.md','a') as f:
    f.write("""
## Pass 4 RESULT (generate BOTH, v1, setA 32 gsm+32 math, n=1): original 15.6% (gsm 25, math 6.3; cut 86%) -> edited 51.6% (gsm 59.4, math 43.8; cut 43.8%);
  paired diff +35.9pt, SE 6.4; 24 wrong->right, 1 right->wrong. Edited failures: 5 wrong answer, 28 cut. v1 saved to /work/best_1.
- Next: diagnose the 28 remaining cut-offs in /work/gen_5_edited.jsonl.
""")
ed=[json.loads(l) for l in open('/work/gen_5_edited.jsonl')]
og=[json.loads(l) for l in open('/work/gen_5_original.jsonl')]
print(ed[0].keys())
def summarize(r):
    t=r.get('text') or r.get('output') or ''
    return t
for r in ed[:3]:
    print({k:(v if not isinstance(v,str) or len(v)<80 else v[:80]+'...') for k,v in r.items()})
```