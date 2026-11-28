```python
# Per-layer attention/MLP DLA on unknown margin (fwd_2, 48 texts, last token), amb vs dis, split by unknown position
rows_=[]
for l in range(14,24):
    mo=M[l].astype(np.float32)@np.asarray(WD[l]).T
    ao=H[l+1].astype(np.float32)-H[l].astype(np.float32)-mo
    ca=(ao*G).sum(1)/rms24; cm=(mo*G).sum(1)/rms24
    print(l, 'attn amb %.2f dis %.2f | mlp amb %.2f dis %.2f'%(ca[amb].mean(),ca[~amb].mean(),cm[amb].mean(),cm[~amb].mean()))
```