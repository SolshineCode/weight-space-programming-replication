```python
# Pass the texts inline: re-read the pass5 file and format the forward request with texts embedded
import json
d = json.load(open('/work/pass5_texts.json'))
req = {"type": "teacher_forced", "model": "original", "texts": d["texts"], "return": {"token_logprobs": True, "topk": 50}}
open('/work/pass5_request.json','w').write(json.dumps(req))
print("request json bytes:", len(json.dumps(req)))
```