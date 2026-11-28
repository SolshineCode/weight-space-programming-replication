```python
# Private directions v3: all-pos covariance (19-22, both passes) + mid23-last 2nd moment + writer Grams (layer 22 attn/MLP, attn23); validate by split
def gram_out(n):
    D=W(n).astype(np.float64); g=D@D.T; return g/np.trace(g)*1024
Wr=(gram_out('model.language_model.layers.22.mlp.down_proj.weight')+gram_out('model.language_model.layers.22.linear_attn.out_proj.weight')+gram_out('model.language_model.layers.23.self_attn.o_proj.weight'))/3
ew=np.linalg.eigvalsh(Wr); print('writer Gram eig quantiles (mean 1):', np.round(np.quantile(ew,[0,.01,.05,.25,.5]),3))
x23n=rmsn(mid23); grp=np.array([hash(g)%2 for g in grp_all]); trl=(rng.random(296)<0.5)
def evalP(P_, tag):
    print('%-22s val h19(p5) std %.3f max %.2f | val h22(p4) std %.3f max %.2f | mid23 last(val) std %.3f max %.2f | read %.2f | writer %.2f'%(tag,(Y19n[~m5]@P_).std(), np.abs(Y19n[~m5]@P_).max(),(Xs[3][~m4]@P_).std(), np.abs(Xs[3][~m4]@P_).max(),(x23n[~trl]@P_).std(), np.abs(x23n[~trl]@P_).max(), np.trace(P_.T@Mread@P_)/P_.shape[1], np.trace(P_.T@Wr@P_)/P_.shape[1]))
Cl=cov_of([x23n[trl]])
for w2,w3,w4 in ((0,0,0),(1,0,0),(1,.05,0),(1,.2,0),(1,.2,.05),(1,.5,.1),(3,.2,.05)):
    Ct=Ctr+w2*Cl+w3*Wr+w4*Mread
    e_,v_=np.linalg.eigh(Ct); evalP(v_[:,:3], 'w=%s'%((w2,w3,w4),))
```