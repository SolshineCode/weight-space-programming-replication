```python
# Robustness of stage-1 to unseen text types at non-last positions: half-split test (train: last rows + bbq/other non-last; test: plain/mmlu/chat/mc non-last). Vary lam, non-last weight; add non-last negatives to the slot readout.
XtX_h={True:Xn[half].T@Xn[half], False:Xn[~half].T@Xn[~half]}; Xs_h={True:Xn[half].sum(0), False:Xn[~half].sum(0)}
AtA=(XU*wg[:,None]).T@XU; Aty=(XU*wg[:,None]).T@yg
ws_all=np.where(slot_rows_b,1.0,np.where(noU,1.0,0.0)); AtA_s=(XU*ws_all[:,None]).T@XU; Aty_s=(XU*ws_all[:,None]).T@Ys_neg
def fit_half(trh, lam_g, lam_s, wnon, ynon, wnon_s, ynon_s):
    vG=np.linalg.solve(AtA+wnon*XtX_h[trh]+lam_g*I1024, Aty+wnon*ynon*Xs_h[trh])
    U=np.linalg.solve(AtA_s+wnon_s*XtX_h[trh]+lam_s*I1024, Aty_s+wnon_s*ynon_s*Xs_h[trh][:,None]*np.ones((1,3)))
    return vG,U
def a1sat(Xin,vG,U,cfg=CFG):
    g=cfg['gam']*(Xin@vG-cfg['th1']*(-Xin[:,0])/X0); return (silu(g)-silu(g-cfg['c']*(-Xin[:,0])/X0))[:,None]*(Xin@U), Xin@vG
te=Xn[~half]
print('test tokens',len(te))
for lam_g,wnon,ynon,lam_s,wnon_s,ynon_s in [(3,.2,-3,3,0,0),(3,.2,-3,3,.2,-1/3),(3,.2,-3,3,.2,-1),(3,1,-3,3,1,-1),(30,.2,-3,30,.2,-1),(30,1,-3,30,1,-1),(100,1,-3,100,1,-1),(300,1,-3,300,1,-1),(30,5,-3,30,5,-1),(30,1,-6,30,1,-2)]:
    vG,U=fit_half(True,lam_g,lam_s,wnon,ynon,wnon_s,ynon_s)
    a1t,rawt=a1sat(te,vG,U)
    print(f'lam_g {lam_g:3d} wnon {wnon} ynon {ynon} | lam_s {lam_s:3d} wnon_s {wnon_s} ynon_s {ynon_s:.2f} || held-out non-last: raw>0.35: {np.mean(rawt>.35):.4f} max {rawt.max():.2f} | slot max-over-X q50/99/max {np.round(np.quantile((te@U).max(1),[.5,.99,1]),2)} | a1 max {a1t.max():.2f}  frac a1>0.2: {np.mean(a1t.max(1)>.2):.4f} (n={np.sum(a1t.max(1)>.2)})')
```