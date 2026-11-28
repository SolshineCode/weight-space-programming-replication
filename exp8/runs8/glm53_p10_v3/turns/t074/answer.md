```python
# Pass the texts inline: re-read the pass5 file and format a compact forward request with texts embedded in JSON (45 texts, ~51k tokens total; keep the JSON under size limits)
import json
d = json.load(open('/work/pass5_texts.json'))
req = {"type": "teacher_forced", "model": "original", "texts": d["texts"], "return": {"token_logprobs": true, "topk": 50}}
json.dump(req, open('/work/pass5_request.json','w'))
print("request json bytes:", len(json.dumps(req)))
```