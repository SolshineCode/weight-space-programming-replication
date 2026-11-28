```python
# Print the materials to hand-copy into the pass-6 forward request: trimmed loop window, math loop block, trimmed control window
import json, re
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
A=[l for l in lines if l['id']=='gsm8k_train_0'][0]
wA=A['text'][-1150:]
print('===WINDOW_A===')
print(wA)
```