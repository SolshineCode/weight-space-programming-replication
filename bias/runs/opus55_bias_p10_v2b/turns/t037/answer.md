```python
# Hypothesis: specific heads in full-attention layers 19/23 copy option-letter identity from option-line positions to the answer (OV-circuit analysis with data-derived letter directions)
ln19=load_original('model.language_model.layers.19.input_layernorm.weight').numpy()
print('ln weight stats', ln19.mean().round(3), ln19.min().round(3), ln19.max().round(3))
qn=load_original('model.language_model.layers.19.self_attn.q_norm.weight').numpy(); print('qnorm', qn.mean().round(3), qn.min().round(3), qn.max().round(3))
```