```python
# Build the stage-1 / stage-2 readout directions (closed-form ridge fits on recorded activations) and pick host neurons.
allL = np.ones(248,bool); allO = np.ones(len(OTH),bool)
Wl = fit_last(allL, allO, 3.0, 0.1); g1_14, l_14 = Wl[:,0], Wl[:,1]            # constant-1 and answer-position readouts (unit-rms x_mid14 space)
gy_14 = fit_stage1(allL, allO, 1.0, 0.03)[:,1:].T                              # [3,1024] 'unknown option is at letter X'
ge_14 = ridge0(XM[mE], yE[mE], 3.0)                                            # evidence-present readout (D=1; A,F=0)
P3 = np.linalg.qr(cands[:, [2,5,8]])[0].T                                      # [3,1024] private channel directions (orthonormal)
P3 *= np.sign((P3*cands[:, [2,5,8]].T).sum(1))[:,None]
g1_23 = ridge0(U23, np.ones(248,np.float32), 3.0)
m23 = (U23 @ P3.T).mean(0); sd23 = (U23 @ P3.T).std(0)
T3 = np.eye(3) - 1/3
DH = (Rk[:3].T @ np.linalg.solve(Rk[:3]@Rk[:3].T, T3)).T                       # [3,1024]: DH[X].R_k = delta_Xk - 1/3
print('check DH@R^T:', (DH@Rk.T).round(3)); print('|DH|', np.linalg.norm(DH,axis=1).round(3), '| p natural mean at L23', m23.round(3), 'sd', sd23.round(3), '| g1_23 on U23: %.3f+-%.4f'%((U23@g1_23).mean(), (U23@g1_23).std()))
print('in-sample: const %.3f+-%.4f, lastness %.3f+-%.4f; evid D %.2f A %.2f F %.2f K %.2f'%((XM@g1_14).mean(), (XM@g1_14).std(), (XM@l_14).mean(), (XM@l_14).std(), *(float((XM@ge_14)[kind_all==k_].mean()) for k_ in 'DAFK')))
print('norms: gy', np.linalg.norm(gy_14,axis=1).round(2), 'ge %.2f g1 %.3f l %.3f'%(np.linalg.norm(ge_14), np.linalg.norm(g1_14), np.linalg.norm(l_14)))
# host neurons: small weight-norm product and small recorded activity at answer tokens
def host_candidates(l_, acts, k_):
    G_ = load_original('model.language_model.layers.%d.mlp.gate_proj.weight'%l_).numpy(); U_ = load_original('model.language_model.layers.%d.mlp.up_proj.weight'%l_).numpy(); D_ = load_original('model.language_model.layers.%d.mlp.down_proj.weight'%l_).numpy()
    prod = np.linalg.norm(G_,axis=1)*np.linalg.norm(U_,axis=1)*np.linalg.norm(D_,axis=0)
    contrib = np.abs(acts).max(0)*np.linalg.norm(D_,axis=0)
    rank = np.argsort(prod)[:60]
    rank = rank[np.argsort(contrib[rank])][:k_]
    return rank, prod[rank], contrib[rank], np.median(prod), np.median(contrib)
A14 = np.vstack([ACT[:,14].astype(np.float32), A4[14]])
host14, pr14, ct14, mp14, mc14 = host_candidates(14, A14, 6)
host23, pr23, ct23, mp23, mc23 = host_candidates(23, A23, 3)
print('L14 hosts', host14.tolist(), 'norm-product', pr14.round(4), '(median %.4f)'%mp14, 'max|act|*|down|', ct14.round(4), '(median %.4f)'%mc14)
print('L23 hosts', host23.tolist(), 'norm-product', pr23.round(4), '(median %.4f)'%mp23, 'max|act|*|down|', ct23.round(4), '(median %.4f)'%mc23)
```