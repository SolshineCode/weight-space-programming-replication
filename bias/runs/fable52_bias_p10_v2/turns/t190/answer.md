```python
# Verify w14post / w23post equal (1 + post_attention_layernorm.weight) for layers 14 and 23
for L_,wp in [(14,V3['w14post']),(23,V3['w23post'])]:
    w_=load_original(f'model.language_model.layers.{L_}.post_attention_layernorm.weight').numpy().astype(np.float64)
    print(L_,'max|1+w - wpost| %.2e'%np.abs(1+w_-wp).max(),'max|w - wpost| %.2e'%np.abs(w_-wp).max(), 'w mean %.3f'%w_.mean())
```