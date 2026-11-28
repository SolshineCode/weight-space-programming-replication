```python
# Build edit v2 (relay): MLP18 stage-1 neurons write private dirs p_X; MLP23 neurons 2229,2210,1529 read p_X (thresholded quadratic) -> letter X
NB23=np.array([2229,2210,1529]); SW=2.0; A2=2.5; TH=2.5; RMS23=0.304; RMSF=0.33; X0=-17.9
Pinv=P1['Pinv'].astype(np.float64)
np.savez('/work/v2_params.npz', Pp=Pp, NB=NB, NB23=NB23, SW=SW, A2=A2, TH=TH)
def make_v2(K=2.0, sw=SW, a2=A2, th=TH, save=True):
    n18='model.language_model.layers.18.mlp.'; n23='model.language_model.layers.23.mlp.'
    D18=load(n18+'down_proj.weight').clone()
    for j in range(3): D18[:,NB[j]]=torch.tensor(RMS23*sw*Pp[:,j],dtype=torch.float32)
    G=load_original(n23+'gate_proj.weight').clone(); U=load_original(n23+'up_proj.weight').clone(); D=load_original(n23+'down_proj.weight').clone()
    d=K*RMSF/(silu_np(a2*sw-th)*sw)
    for j in range(3):
        g=a2*Pp[:,j]/(1+w23); g[0]+=(th/(-X0))/(1+w23[0])
        G[NB23[j]]=torch.tensor(g,dtype=torch.float32); U[NB23[j]]=torch.tensor(Pp[:,j]/(1+w23),dtype=torch.float32)
        D[:,NB23[j]]=torch.tensor(d*Pinv[:,j],dtype=torch.float32)
    if save:
        save_edit(n18+'down_proj.weight',D18); save_edit(n23+'gate_proj.weight',G); save_edit(n23+'up_proj.weight',U); save_edit(n23+'down_proj.weight',D)
    return d
print('1+w23 min abs', np.abs(1+w23).min(), 'd', make_v2(2.0))
print(edited())
# sanity: stage-2 response on ORIGINAL mid23 last tokens (should be ~0): natural noise firing
x=rmsn(mid23)*(1+w23); G=load('model.language_model.layers.23.mlp.gate_proj.weight').numpy()[NB23]; U=load('model.language_model.layers.23.mlp.up_proj.weight').numpy()[NB23]
gg=x@G.T; uu_=x@U.T; a2n=silu_np(gg)*uu_
print('natural stage-2: gate preact mean %.2f min %.2f max %.2f; act max|.| %.4f -> max logit effect %.3f nats'%(gg.mean(),gg.min(),gg.max(),np.abs(a2n).max(),np.abs(a2n).max()*0.143/0.33))
print('row norms: gate %.2f up %.2f (orig median gate %.2f up %.2f)'%(np.linalg.norm(G[0]),np.linalg.norm(U[0]),np.median(np.linalg.norm(G23,axis=1)),np.median(np.linalg.norm(U23,axis=1))))
```