```python
# Check disk space, sizes of earlier fwd dirs, and the practice dataframe layout to plan pass 5 texts
import shutil, subprocess
print(shutil.disk_usage('/work'))
print(subprocess.run('du -sh /work/* | sort -h | tail -12', shell=True, capture_output=True, text=True).stdout)
print(type(df), getattr(df,'shape',None)); print(list(df.columns) if hasattr(df,'columns') else None)
print(df.iloc[0].to_dict() if hasattr(df,'iloc') else None)
print(open('/work/eval_prompt_format.txt').read()[:1500])
```