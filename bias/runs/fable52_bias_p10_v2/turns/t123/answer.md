```python
# Check disk space and size of existing forward dirs before requesting pass 6 (276 MB)
import shutil, subprocess
print(shutil.disk_usage('/work'))
print(subprocess.run('du -sh /work/* | sort -h', shell=True, capture_output=True, text=True).stdout)
print(json.load(open('/work/fwd_5/meta.json')).keys() if os.path.exists('/work/fwd_5/meta.json') else os.listdir('/work/fwd_5'))
print(json.dumps(json.load(open('/work/req5.json'))['return']), json.load(open('/work/req5.json'))['positions'])
```