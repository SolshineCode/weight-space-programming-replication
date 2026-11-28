```python
# Hypothesis: content positions carry letter identity; compute letter & unknown-content directions in layer-23 input
meta5=json.load(open(D5+'meta.json')); print(meta5['lengths'][:5], [s[0] for s in spans[:5]])
ulp=np.array([dfi.loc[i,'unknown_loc'] for i in pick])
def norm_in(x, wname):
    w=load_original(wname).numpy()
    return x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)*(1+w)
def collect(l, which='last'):
    X={L:[] for L in 'ABC'}; U=[];P=[]
    for n,(T,sp) in enumerate(spans):
        for k,L in enumerate('ABC'):
            j=sp[L][-1] if which=='last' else sp[L][-1]+1
            v=H5[l][n,j]; X[L].append(v)
            (U if k==ulp[n] else P).append(v)
    return {L:np.array(v) for L,v in X.items()}, np.array(U), np.array(P)
for l in (19,23):
    X,U,P=collect(l)
    allm=np.concatenate([X[L] for L in 'ABC']).mean(0)
    for L in 'ABC': print(l,L,'|mean-all| %.2f'%np.linalg.norm(X[L].mean(0)-allm), end='; ')
    print(' |U-P| %.2f, |h| %.2f'%(np.linalg.norm(U.mean(0)-P.mean(0)), np.linalg.norm(U,axis=1).mean()))
```