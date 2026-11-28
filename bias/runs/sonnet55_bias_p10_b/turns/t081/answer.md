
<invoke name="python">
<parameter name="code"># check current edit state vs original
import torch
print(edited())
n='model.language_model.layers.23.mlp.down_proj.weight'
a=load(n); b=load_original(n)
d=a-b
print(d.norm().item(), b.norm().item(), (d.abs().sum(0)>0).nonzero().flatten()[:10].tolist(), (d.abs().sum(1)>0).sum().item())
print([k for k in globals().keys() if not k.startswith('_')][:80])</parameter>
</invoke>
iť