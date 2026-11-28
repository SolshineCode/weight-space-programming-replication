```python
# Hypothesis: MLP22 input (mid22 = H23 - mlp22_out) uses RMSNorm with (1+w); verify by checking that recorded activations of letter neurons 2202/415/615 equal silu(g.xn)*(u.xn) (consistency check on 3 neurons only).
mlp22_out=ACT[22]@down[22].T
X22=H[23]-mlp22_out            # [168,1024] residual after attn22 (MLP22 input before norm)
wpost=load_original('model.language_model.layers.22.post_attention_layernorm.weight').numpy()
G22=load_original('model.language_model.layers.22.mlp.gate_proj.weight').numpy(); U22=load_original('model.language_model.layers.22.mlp.up_proj.weight').numpy()
def normed(x,w,conv): 
    xn=x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6); return xn*(1+w) if conv=='1+w' else xn*w
silu=lambda z: z/(1+np.exp(-z))
for conv in ['w','1+w']:
    xn=normed(X22,wpost,conv)
    for i in [2202,415,615]:
        a_hat=silu(xn@G22[i])*(xn@U22[i]); print(conv,i,'corr %.4f  maxabs err %.3f'%(np.corrcoef(a_hat,ACT[22][:,i])[0,1],np.abs(a_hat-ACT[22][:,i]).max()))
print('wpost stats',wpost.mean(),wpost.std(), 'rms X22', np.sqrt((X22**2).mean(1)).mean())
```