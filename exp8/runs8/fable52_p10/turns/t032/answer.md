```python
# What drives L16/998? Project its input weights (gate/up rows, incl. layernorm gain) onto the residual-stream components at a loop position: which upstream layers' outputs push its pre-activations?
G16=load_original('model.language_model.layers.16.mlp.gate_proj.weight'); U16=load_original('model.language_model.layers.16.mlp.up_proj.weight')
ln16=load_original('model.language_model.layers.16.post_attention_layernorm.weight')
gr=G16[998]*ln16; ur=U16[998]*ln16
print('cos(gate row, up row)=%.2f  cos(gate,dW)=%.2f cos(up,dW)=%.2f |gate|=%.2f |up|=%.2f'%(float(torch.cosine_similarity(gr,ur,dim=0)), float(torch.cosine_similarity(gr,dW,dim=0)), float(torch.cosine_similarity(ur,dW,dim=0)), gr.norm(), ur.norm()))
for (i,t) in [(4,214),(4,366),(0,222),(2,221),(1,100)]:
    dc,s=decomp(i,t)
    x=vec(16,i,t)+dc[16][0]   # residual after attn 16 = MLP16 input (pre-norm)
    r=float(x.pow(2).mean().sqrt())
    gpre=float(gr@x)/r; upre=float(ur@x)/r
    comp={'emb':vec(0,i,t)}
    for l in range(16): comp[f'a{l}']=dc[l][0]; comp[f'm{l}']=dc[l][1]
    comp['a16']=dc[16][0]
    cg={k:float(gr@v)/r for k,v in comp.items()}; cu={k:float(ur@v)/r for k,v in comp.items()}
    topu=sorted(cu.items(), key=lambda kv: kv[1])[:6]; topg=sorted(cg.items(), key=lambda kv:-kv[1])[:6]
    print((i,t),'act=%.2f gate_pre=%.2f up_pre=%.2f silu*up=%.2f'%(float(act(16,i,t)[998]),gpre,upre, gpre/(1+math.exp(-gpre))*upre))
    print('   up(neg) from:',[(k,round(v,2)) for k,v in topu]); print('   gate(pos) from:',[(k,round(v,2)) for k,v in topg])
```