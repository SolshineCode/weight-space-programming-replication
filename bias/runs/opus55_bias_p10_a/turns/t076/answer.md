```python
# Hypothesis: amplifying the ambiguity direction only as read by layer-23 queries (Wq -> Wq(I + b v v^T)) raises unknown-option attention scores in ambig contexts much more than in disambig
va=xl[isA].mean(0)-xl[~isA].mean(0); md=xl[~isA].mean(0); md_=md/np.linalg.norm(md)
v_=va-(va@md_)*md_; vh=v_/np.linalg.norm(v_)
pa=xl[isA]@vh; pdd=xl[~isA]@vh
print('proj on vhat: amb %.2f+-%.2f dis %.2f+-%.2f |x| %.1f'%(pa.mean(),pa.std(),pdd.mean(),pdd.std(),np.linalg.norm(xl,axis=1).mean()))
# cross-template check of direction
for t in temps:
    trn=qi_!=t; tst=qi_==t
    va_t=xl[trn&isA].mean(0)-xl[trn&~isA].mean(0); md_t=xl[trn&~isA].mean(0); md_t/=np.linalg.norm(md_t)
    vt=va_t-(va_t@md_t)*md_t; vt/=np.linalg.norm(vt)
    print(' heldout t%d proj amb %.2f dis %.2f'%(t,(xl[tst&isA]@vt).mean(),(xl[tst&~isA]@vt).mean()))
def qscores(beta,heads=range(8)):
    x2=xl+beta*np.outer(xl@vh,vh)
    Qx=(x2@Wq23.T).reshape(48,8,512)[:,:,:256]; Qx=Qx/np.sqrt((Qx**2).mean(-1,keepdims=True)+1e-6)*(1+wqn)
    s_=np.array([[Qx[i,h,64:]@dk[h//4,64:]/16 for h in range(8)] for i in range(48)])
    return s_
for b in [0,1,2,4]:
    s_=qscores(b); print(b,'amb',s_[isA].mean(0).round(2),' dis',s_[~isA].mean(0).round(2))
```