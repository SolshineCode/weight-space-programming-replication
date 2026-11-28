```python
# Does the L22/573 suppressor read the direction written by L16/998 (i.e. would ablating 998 also remove the suppression)? Compare its input rows with 998's output direction and the Wait unembedding direction; same for the other suppressors.
def rows(l,j):
    G=load_original(f'model.language_model.layers.{l}.mlp.gate_proj.weight')[j]; Uu=load_original(f'model.language_model.layers.{l}.mlp.up_proj.weight')[j]
    ln=load_original(f'model.language_model.layers.{l}.post_attention_layernorm.weight')
    return G*ln, Uu*ln
w998=-DOWN[16][:,998]   # direction written when 998 fires (act negative)
cs=torch.cosine_similarity
for (l,j) in [(22,573),(20,405),(18,881),(17,1915),(20,1111),(23,3041)]:
    gr,ur=rows(l,j)
    wout=DOWN[l][:,j]
    print((l,j),'cos(gate,w998out)=%.2f cos(up,w998out)=%.2f | cos(gate,dW)=%.2f cos(up,dW)=%.2f | cos(own out, w998out)=%.2f cos(own out,dW)=%.2f'%(cs(gr,w998,dim=0),cs(ur,w998,dim=0),cs(gr,dW,dim=0),cs(ur,dW,dim=0),cs(wout,w998,dim=0),cs(wout,dW,dim=0)))
# reference: typical |cos| of random neuron input rows with w998
G22=load_original('model.language_model.layers.22.mlp.gate_proj.weight'); c=torch.nn.functional.cosine_similarity(G22, w998[None,:], dim=1); print('L22 gate rows vs w998: std %.3f, max %.2f, min %.2f; z(573)=%.1f'%(c.std(), c.max(), c.min(), (c[573]-c.mean())/c.std()))
U22=load_original('model.language_model.layers.22.mlp.up_proj.weight'); c2=torch.nn.functional.cosine_similarity(U22, w998[None,:], dim=1); print('L22 up rows vs w998: std %.3f; z(573)=%.1f'%(c2.std(), (c2[573]-c2.mean())/c2.std()))
```