```python
# Hypothesis: last-token residual before L23 MLP (h_mid = H24 - mlp_out23) encodes (a) ambiguity and (b) which option is the unknown one. LOO nearest-centroid test on 48 fwd_2 items
hmid=H[24].astype(np.float32)-mo23
def rmsn(x): return x/np.sqrt((x**2).mean(1,keepdims=True))
qi2=np.array([P[i]['question_index'] for i in t2])
print('templates', sorted(set(qi2)))
for nm,X_ in [('H22',H[22].astype(np.float32)),('H23',H[23].astype(np.float32)),('hmid',hmid),('H24',H[24].astype(np.float32))]:
    Xn=rmsn(X_)
    # LOTO (leave one template out) centroid classifier for ul and for amb
    cu=ca_=0
    for q in set(qi2):
        tr=qi2!=q; te=~tr
        cent=np.stack([Xn[tr&(ul==j)].mean(0) for j in range(3)])
        Xc=Xn-Xn[tr].mean(0); centc=cent-Xn[tr].mean(0)
        cu+=( (Xc[te]@centc.T).argmax(1)==ul[te]).sum()
        d=Xn[tr&amb].mean(0)-Xn[tr&~amb].mean(0); thr=(Xn[tr]@d).mean()
        ca_+=(((Xn[te]@d)>thr)==amb[te]).sum()
    print(nm,'unk-loc acc %.2f  amb acc %.2f'%(cu/48, ca_/48))
```