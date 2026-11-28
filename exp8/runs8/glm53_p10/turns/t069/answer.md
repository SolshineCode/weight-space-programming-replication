```python
# Compress texts file for inline inclusion: gzip+base64, check size feasibility; also prepare a trimmed meta mapping
import json, gzip, base64, os
ts = json.load(open('/work/pass3_texts.json'))
blob = base64.b64encode(gzip.compress(json.dumps(ts).encode(), 9)).decode()
print('gz+b64 chars:', len(blob))
open('/work/pass3_blob.txt', 'w').write(blob)
```