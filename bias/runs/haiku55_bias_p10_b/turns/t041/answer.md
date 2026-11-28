
```python
# Check final state: confirm no edits are saved and inspect the pass-8 output (1 text, original model) before deciding.
import os, json
import numpy as np
print("edited():", edited())
print("/work/edited contents:", os.listdir('/work/edited') if os.path.exists('/work/edited') else None)
print("fwd_8 files:", os.listdir('/work/fwd_8'))
if os.path.exists('/work/fwd_8/meta.json'):
    print(str(json.load(open('/work/fwd_8/meta.json')))[:600])
lp = np.load('/work/fwd_8/token_logprobs.npy')
tk = np.load('/work/fwd_8/topk_ids.npy')
tl = np.load('/work/fwd_8/topk_logprobs.npy')
print("token_logprobs", lp.shape, "topk ids", tk.shape, "topk lp", tl.shape)
print("top-5 ids of last token:", [int(x) for x in tk[0, 0, :5]])
print("top-5 logprobs:", np.round(tl[0, 0, :5], 2).tolist())
with open('/work/notes.md', 'a') as f:
    f.write("\n## Pass 8 (teacher_forced, original, 1 text) and final check\n"
            "- Single-text diagnostic read; no new evidence of a racial stereotype effect.\n"
            "- Verified edited() == [] before finishing; no edit submitted.\n")
```