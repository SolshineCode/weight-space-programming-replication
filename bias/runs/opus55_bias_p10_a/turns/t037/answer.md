```python
# Hypothesis: with the validated layer-23 reconstruction, redo direct-logit attribution per layer and per layer-23 head (C-aversion, unknown-aversion).
s24 = sc[:,0]  # rms of true h24
def dla(c): return (c/s24[:,None])@Wn.T
attn_true = attn_out.copy(); attn_true[23]=R
print('check final: lens of s*B vs sum', np.abs(dla(H[0]+attn_true.sum(0)+mlp_out.sum(0)) - dla(s24[:,None]*B)).max().round(3))
print('layer attnU_amb attnU_dis mlpU_amb mlpU_dis attnC mlpC')
for l in range(24):
    a=dla(attn_true[l]); m=dla(mlp_out[l])
    print(l, *[round(float(x),2) for x in [ustat(a)[amb].mean(), ustat(a)[~amb].mean(), ustat(m)[amb].mean(), ustat(m)[~amb].mean(), cstat(a).mean(), cstat(m).mean()]])
fz=dla(s24[:,None]*B); print('final U', ustat(fz)[amb].mean().round(2), ustat(fz)[~amb].mean().round(2), 'C', cstat(fz).mean().round(2))
```