```python
# Transmission stage1->stage2: recover s (stage-2 'up' preact) and compare with stage-1 act; decompose stage-1 failures into gate vs slot.
import torch
for nm in ['pre8','mid23e','s8','cf8','x18_p8','G23e','U23e','D23e','m23e','u24e','pred_t2','t1','t2','tu']:
    v=globals()[nm]; print(nm, getattr(v,'shape',type(v)))
G18=load('model.language_model.layers.18.mlp.gate_proj.weight').numpy(); U18=load('model.language_model.layers.18.mlp.up_proj.weight').numpy()
g8=x18_p8@G18[NB].T; u8=x18_p8@U18[NB].T
silu=lambda z: z/(1+np.exp(-z))
print('stage1 recon err', np.abs(silu(g8)*u8-a1).max())
print('gate preact amb',q(g8[amb8,0]),'dis',q(g8[~amb8,0]),' (same for 3 neurons?',np.abs(g8-g8[:,:1]).max(),')')
print('slot up@unk amb',q(u8[idx,unk8][amb8]),' fails: gate',q(g8[fail,0]),' up@unk',q(u8[idx,unk8][fail]), ' up argmax ok',np.mean(u8[fail].argmax(1)==unk8[fail]))
print('all amb: up argmax==unk',np.mean(u8[amb8].argmax(1)==unk8[amb8]), ' dis:',np.mean(u8[~amb8].argmax(1)==unk8[~amb8]))
```