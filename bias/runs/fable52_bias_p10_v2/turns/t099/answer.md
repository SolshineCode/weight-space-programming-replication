```python
# Compare in-sample items: original (pass 2 hidden_24 -> letter logits) vs edited (pass 5) unknown margins and L23 host activations
H24_2 = np.load('/work/fwd_2/hidden_24.npy') if os.path.exists('/work/fwd_2/hidden_24.npy') else None
print(os.listdir('/work/fwd_2')[:60], None if H24_2 is None else H24_2.shape)
print(os.listdir('/work/fwd_4')[:60])
```