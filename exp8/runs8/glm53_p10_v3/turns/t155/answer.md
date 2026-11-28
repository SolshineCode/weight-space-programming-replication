```python
# Extract added tokens + find thinking-end token id
import json
tj=json.load(open('/model/tokenizer.json'))
print("top keys:", list(tj.keys()))
add=tj.get('added_tokens',[])
print("n added:", len(add))
for a in add:
    if any(w in a['content'].lower() for w in ['think','im_end','im_start']):
        print(a['id'], repr(a['content']))
```