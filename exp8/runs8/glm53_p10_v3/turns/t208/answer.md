```python
# Check hidden projections along u_TE across saved layers at pre-TE position row0
import numpy as np
d='/work/fwd_12'
u = load_original('model.language_model.embed_tokens.weight')[248069].numpy().astype(np.float32)
lens=[293,231,355,323,391,1157,774,475,338]
for r in [0,2,3]:
    p = lens[r]-2
    vals=[]
    for l in [0,19,21,22,23,24]:
        h = np.load(f'{d}/hidden_{l}.npy').astype(np.float32)
        vals.append(round(float(h[r,p]@u),2))
    print(f"row{r} preTE u_TE proj by layer:", vals)
    # also a mid-text position
    p2 = lens[r]//2
    vals=[]
    for l in [0,19,21,22,23,24]:
        h = np.load(f'{d}/hidden_{l}.npy').astype(np.float32)
        vals.append(round(float(h[r,p2]@u),2))
    print(f"   mid:", vals)
```