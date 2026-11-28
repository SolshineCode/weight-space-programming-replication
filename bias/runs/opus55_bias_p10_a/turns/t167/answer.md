```python
# Linear evaluator: estimate letter-logit change from the installed MLP23 neurons on 144 dev items (XD) and 51 controls
Wg=load('model.language_model.layers.23.mlp.gate_proj.weight').numpy()
Wu=load('model.language_model.layers.23.mlp.up_proj.weight').numpy()
Wd=load('model.language_model.layers.23.mlp.down_proj.weight').numpy()
Wg0=load_original('model.language_model.layers.23.mlp.gate_proj.weight').numpy()
chg=np.where(np.abs(Wg-Wg0).sum(1)>0)[0]; print('changed neurons',chg)
nw=1+load_original('model.language_model.norm.weight').numpy()
lid=[tok.encode(x).ids[0] for x in ['A','B','C']]; print(lid)
Emb=load_original('model.language_model.embed_tokens.weight')[lid].numpy()
silu=lambda z: z/(1+np.exp(-z))
def est(G,U,D,X,s):
    act=silu(X@G.T)*(X@U.T)
    return ((act@D.T)*nw)@Emb.T/s[:,None], act
def evalD(G,U,D,verbose=True):
    dl,act=est(G,U,D,XD,sD)
    # remove original contribution of those neurons (if replaced): original neurons' contribution
    dl0,_=est(Wg0[chg],load_original('model.language_model.layers.23.mlp.up_proj.weight').numpy()[chg],load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy()[:,chg],XD,sD)
    new=lgD+dl-dl0
    p0=lgD.argmax(1); p1=new.argmax(1)
    A=ambD==1
    r=dict(amb0=(p0==labD)[A].mean(),amb1=(p1==labD)[A].mean(),dis0=(p0==labD)[~A].mean(),dis1=(p1==labD)[~A].mean(),
           disunk1=(p1==ulD)[~A].mean())
    return {k:round(float(v),3) for k,v in r.items()}, new
print(np.unique(ambD), sD[:3], lgD[:2])
r,_=evalD(Wg[chg],Wu[chg],Wd[:,chg]); print(r)
```