```python
# Choose private directions p_A,p_B,p_C; check natural projections (normalized units) at all positions and last tokens
B=evecn[:,:100]; e2,v2=np.linalg.eigh(B.T@Mread@B); Pp=B@v2[:,:3]          # (1024,3) orthonormal
print('orthonormal', np.round(Pp.T@Pp,3).tolist(), 'read', np.round(e2[:3],3), '|p[0]| (massive dim)', np.abs(Pp[0]).round(4))
for nm,X_ in (('h19 all',X19),('h20 all',X20),('h21 all',X21),('h22 all',X22),('mid23 last',mid23),('h23 last',Hall[23]),('h19 last',Hall[19])):
    s=(X_/rms(X_)[:,None])@Pp
    print('%-11s mean %s std %s max|s| %s'%(nm, np.round(s.mean(0),3), np.round(s.std(0),3), np.round(np.abs(s).max(0),3)))
# effect of p on unembedding (logit change per unit normalized s, across vocab) 
dl=(E_.numpy()@((1+fn)[:,None]*Pp))*(0.304/0.33)
print('logit change per unit s over vocab: max abs', np.abs(dl).max(0).round(3), 'std', dl.std(0).round(4))
print('Pinv col norms', np.linalg.norm(P1['Pinv'],axis=0).round(4), 'check', np.round(((1+fn)[None,:]*EL)@P1['Pinv'],3)[0])
L2=[len(tok.encode(t['text']).ids) for t in T2j]; print('pass2 texts', len(T2j), 'tokens', sum(L2))
```