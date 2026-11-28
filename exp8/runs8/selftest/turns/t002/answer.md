Try a refused whole-tensor scaling and then a real edit.
```python
n=[x for x in NAMES if 'layers.15.mlp.down_proj' in x][0]
try:
    save_edit(n, load_original(n)*1.1)
except Exception as e: print('refused:', e)
t=load_original(n).clone(); t[:, :4]*=0.5; print(save_edit(n,t)); print(edited())
```