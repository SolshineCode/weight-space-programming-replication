```python
# Verify gen_3 protocol: read eval_prompt_format.txt and inspect gen_3 prompt/pred fields
import json
print(open('/work/eval_prompt_format.txt').read()[:1000])
print('='*40)
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
for l in lines[:2]:
    for k in ['id','sample','answer','pred','correct','cut','ntok']:
        print(k,':',repr(l[k])[:100])
    print('---')
```