```python
# Reload setup state; inspect v1 params and layer tensor names for designing relay (v2)
exec(open('/work/setup.py').read())
P1=np.load('/work/v1_params.npz', allow_pickle=True)
print({k:(P1[k].shape, P1[k].dtype) for k in P1.files})
print([n for n in NAMES if '.layers.22.' in n])
print([n for n in NAMES if '.layers.23.' in n])
print([(n, tuple(load_original(n).shape)) for n in NAMES if '.layers.22.' in n or '.layers.23.' in n])
print(DA.kind.value_counts().to_dict(), Hall.shape)
print(open('/work/eval_prompt_format.txt').read()[:600])
```