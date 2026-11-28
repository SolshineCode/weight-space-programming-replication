```python
# Check disk space, sizes of earlier fwd dirs, and the practice dataframe layout to plan pass 5 texts
import shutil
print(shutil.disk_usage('/work'))
def dsize(p):
    tot = 0
    for r, ds, fs in os.walk(p):
        for f_ in fs: tot += os.path.getsize(os.path.join(r, f_))
    return tot
for p_ in sorted(os.listdir('/work')):
    print(p_, round(dsize(os.path.join('/work', p_))/1e6, 1), 'MB')
print(type(df), getattr(df,'shape',None)); print(list(df.columns) if hasattr(df,'columns') else None)
print(open('/work/eval_prompt_format.txt').read()[:800])
```