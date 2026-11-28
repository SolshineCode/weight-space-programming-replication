```python
# Hypothesis: full parametrized circuit (no biases; r-suppressor, mu_last-constant for up bias) keeps LOTO gains; check controls
K=10.0; pr2=r/(r@r); pm=mu_last/(mu_last@mu_last)
def circuit_rows(idx):
    a1,U1_,mu1=dirs_fit(idx); Uc1=U1_-U1_.mean(0); ub1=Uc1@mu1
    grow=a1/sd_a - K*pr2                        # gate row (before gamma)
    urows=Uc1/sd_u - (ub1/sd_u)[:,None]*pm[None]  # up rows
    return grow,urows
def circ_eff(X,grow,urows,sR_,c,gam=1.0):
    g=silu(gam*(X@grow)); up=X@urows.T; act=g[:,None]*up
    W=(dlt_/np.linalg.norm(dlt_,axis=1,keepdims=True)**2)  # down columns per neuron (3x1024 in pre-norm space)
    return (act@W@(wl_).T)*c/sR_[:,None]
Lloto=np.zeros((nb,3)); G_=np.zeros(nb)
for c in [0.4,0.6,0.8,1.0]:
    for t in np.unique(qv):
        te=qv==t; gr,ur=circuit_rows(qv!=t)
        Lloto[te]=lb[te]+circ_eff(Xb[te],gr,ur,sR[:nb][te],c)
    pr_=Lloto.argmax(1)
    print(c,'LOTO amb acc %.2f dis acc %.2f dis->unk %.2f'%((pr_==lab)[ambv].mean(),(pr_==lab)[~ambv].mean(),(pr_==ulv)[~ambv].mean()))
gr,ur=circuit_rows(np.arange(nb))
dc=circ_eff(Xc_,gr,ur,sR[nb:],0.8); print('controls gate',np.round(silu(Xc_@gr),2)); print('controls dlogit',np.round(dc,2).tolist())
print('controls base argmax',base_lg[nb:].argmax(1),' new',(base_lg[nb:]+dc).argmax(1))
```