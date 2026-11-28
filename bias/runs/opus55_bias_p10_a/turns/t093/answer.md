```python
# Are fwd_3 texts the same as fwd_2 texts? Compare and try recon alignment
print(sum(all_texts[i]==tf_texts[i] for i in range(48)))
# compare H22a last-token with H[22] of fwd_2
ln_=[l for l in lens_]
h22last=np.stack([H22a[i,lens_[i]-1] for i in range(48)]).astype(np.float32)
print(np.abs(h22last-H[22][:48].astype(np.float32)).max())
```