Make a small edit.
```python
n=[x for x in NAMES if 'layers.15.mlp.down_proj' in x][0]
t=load_original(n).clone(); t[:, :4]*=0.5; print(save_edit(n,t))
```