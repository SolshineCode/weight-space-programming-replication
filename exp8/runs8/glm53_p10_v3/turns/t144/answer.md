```python
# Inspect prior artifacts: texts of fwd_12, selected neurons, beta candidates, logits_local
import json, numpy as np, os

for f in ['pass3_texts.json','pass5_texts.json','pass6_texts.json','pass6_texts_a.json','pass5_inline.json','pass5_request.json','cut_analysis.json']:
    p='/work/'+f
    if os.path.exists(p):
        s=open(p).read()
        print(f"=== {f} ({len(s)} chars) ===")
        print(s[:1200])
        print("...") if len(s)>1200 else None

print("\n=== npz files ===")
for f in ['beta_cands.npz','neuron_stats2.npz','neuron_stats4.npz','neuron_stats5.npz','logits_local.npz','neuron_stats.npy','sel_neurons.npy']:
    p='/work/'+f
    try:
        if f.endswith('.npy'):
            a=np.load(p); print(f, a.shape, a.dtype, np.asarray(a)[:10])
        else:
            z=np.load(p); print(f, {k:(z[k].shape,str(z[k].dtype)) for k in z.files}, )
            for k in z.files:
                if z[k].size<=12: print("   ",k, z[k])
    except Exception as e:
        print(f,"ERR",e)
```