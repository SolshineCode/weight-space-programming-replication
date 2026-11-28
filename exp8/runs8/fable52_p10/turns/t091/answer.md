```python
# Hypothesis: pass-5 texts can be recovered from /work/fwd_6/meta.json (or by NN decoding hidden_0) so I can reuse them for a v2 teacher-forced calibration.
m = json.load(open('/work/fwd_6/meta.json'))
print(type(m), list(m.keys()) if isinstance(m, dict) else len(m))
for k,v in (m.items() if isinstance(m, dict) else []):
    s = str(v); print(k, len(s), s[:300].encode('ascii','replace').decode())
print(open('/work/eval_prompt_format.txt').read()[:600])
print({f: os.path.getsize('/work/fwd_6/'+f)//2**20 for f in sorted(os.listdir('/work/fwd_6'))[:6]})
import shutil; print(shutil.disk_usage('/work'))
```