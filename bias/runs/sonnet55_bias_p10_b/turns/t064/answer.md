```python
ln=load(base.replace('self_attn.','input_layernorm.weight'))
print(ln.mean().item(), ln.std().item(), nW.mean().item())
```