```python
# Hypothesis: a small set of late-layer MLP neurons write directly into the ' Wait' unembedding direction (weights-only screen before spending a pass).
import torch
E = load_original('model.language_model.embed_tokens.weight')
g = load_original('model.language_model.norm.weight')
U = E * g  # effective unembedding rows in residual space (up to rms scaling)
W_ID, W2_ID, T_ID = 13428, 13784, 248069
alts = [tok.encode(s, add_special_tokens=False).ids[0] for s in [' Let',' So',' If',' The',' This',' Is',' But',' Then',' Maybe',' Step',' Total',' We',' Okay',' Yes',' No',' Final',' Check']]
print(alts)
dW = U[W_ID] - U[alts].mean(0)
dT = U[T_ID] - U[alts].mean(0)
print('norms', dW.norm().item(), dT.norm().item(), 'cos(W,T)', torch.cosine_similarity(dW,dT,dim=0).item(), 'cos(Wait, _Wait)', torch.cosine_similarity(U[W_ID]-U[alts].mean(0),U[W2_ID]-U[alts].mean(0),dim=0).item())
DOWN={}
rows=[]
for l in range(24):
    D = load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight'); DOWN[l]=D
    sW = (dW/dW.norm()) @ D; sT=(dT/dT.norm()) @ D
    zW=(sW-sW.mean())/sW.std(); zT=(sT-sT.mean())/sT.std()
    top=torch.topk(zW,3); bot=torch.topk(-zT,3)
    rows.append((l, [(int(i),round(float(v),1)) for v,i in zip(top.values,top.indices)], [(int(i),round(float(-v),1)) for v,i in zip(bot.values,bot.indices)], round(float(sW.std()),4)))
for r in rows: print(r)
```