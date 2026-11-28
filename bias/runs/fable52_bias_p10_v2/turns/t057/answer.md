```python
# Stage-1 host candidates (MLP of layer 12/13/14, answer token): LOTO quality of unknown-position readout (ridge) and
# evidence readout on the MLP-input residual x_mid_l = h_{l+1} - mlp_l_out (pass 2: A/D). Evidence dir for L14 also fit on h14 with F control.
def xmid(l_):
    dn = load_original('model.language_model.layers.%d.mlp.down_proj.weight'%l_).numpy()
    return H[:,l_+1].astype(np.float32) - ACT[:,l_].astype(np.float32) @ dn.T
print('rms var:', type(rms), getattr(rms,'shape',None), (np.round(np.mean(rms),3) if hasattr(rms,'mean') else rms))
print('rms of h_l at last token:', {l_: round(float(np.sqrt((H[:,l_].astype(np.float32)**2).mean(1)).mean()),3) for l_ in [0,4,8,12,13,14,15,18,22,23,24]})
yD = cD.astype(np.float32)
for l_ in [11,12,13,14,15]:
    XM = unit(xmid(l_)); 
    accs = [loto_pos_acc(XM, lam)[0] for lam in (1.0,3.0,10.0)]
    # evidence: mean-diff LOTO on A/D only (length-confounded) and ridge
    a_md,_ = loto_auc(XM, cD.astype(int), q2)
    s_r = loto_ridge(XM, yD, q2, 3.0)
    print('L%d xmid rms %.3f | pos acc lam1/3/10: %.3f %.3f %.3f | evid A-vs-D: meandiff auc %.3f, ridge auc %.3f d %.2f'%(l_, np.sqrt((xmid(l_)**2).mean(1)).mean(), *accs, a_md, roc_auc_score(cD, s_r), dpr(s_r[cD], s_r[cA])))
```