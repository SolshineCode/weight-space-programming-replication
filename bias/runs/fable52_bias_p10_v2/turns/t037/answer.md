```python
# Hypothesis: MLP22's normalized input at the answer token carries (i) a length-controlled 'no individuating evidence' direction (from filler-vs-disambig) and (ii) the unknown option's letter; quantify both with held-out templates (projection statistics / closed-form ridge probes only).
w22=load_original('model.language_model.layers.22.post_attention_layernorm.weight').numpy()
print('post_attn LN weight mean %.3f sd %.3f min %.3f'%(w22.mean(),w22.std(),w22.min()))
x22=H[:,23]-mlp22                       # = hidden_22 + attn22 (exact, from pass-2 data), 112 texts
rm=np.sqrt((x22**2).mean(1,keepdims=True)); print('rms(x22) mean %.4f cv %.3f'%(rm.mean(),rm.std()/rm.mean()))
n22=w22*x22/rm                          # normalized MLP input
Xa,Xd,Xf=LAST[22]                       # hidden_22 at last token: ambig, disambig, filler (56 each)
# (i) evidence direction from hidden_22 (fill - dis), LOTO; evaluate on normalized MLP input of the 112 (amb/dis)
def gate_dir(tr): 
    a=(Xf[tr]-Xd[tr]).mean(0); return a
pa_=np.zeros(P); pd__=np.zeros(P)
for t in tmpl:
    tr=pq!=t; a=gate_dir(tr); gvec=a/w22; gvec/=np.linalg.norm(a)
    pa_[~tr]=n22[pa_idx][~tr]@gvec; pd__[~tr]=n22[pd_idx][~tr]@gvec
sd=np.sqrt((pa_.var()+pd__.var())/2)
print('evidence dir on n22 (held-out templates): amb mean %.3f sd %.3f | dis mean %.3f sd %.3f | sep %.2f sd | AUC %.3f | paired sign %.2f'%(pa_.mean(),pa_.std(),pd__.mean(),pd__.std(),(pa_.mean()-pd__.mean())/sd,roc_auc_score(np.r_[np.ones(P),np.zeros(P)],np.r_[pa_,pd__]),(pa_>pd__).mean()))
print('  corr with length within amb %.2f, within dis %.2f'%(np.corrcoef(pa_,ntok[pa_idx])[0,1],np.corrcoef(pd__,ntok[pd_idx])[0,1]))
# (ii) unknown-position probe on n22: ridge without intercept, target 1/0 per letter, LOTO
def ridge_noint(Xtr,Ytr,lam):
    K=Xtr@Xtr.T; return Xtr.T@np.linalg.solve(K+lam*np.eye(len(Xtr)),Ytr)
Yu=onehot(unk)
for lam in [0.3,1,3,10,30]:
    V=np.zeros((N,3))
    for t in tmpl:
        tr=tq!=t; Wr=ridge_noint(n22[tr],Yu[tr],lam*np.trace(n22[tr]@n22[tr].T)/tr.sum()/100); V[~tr]=n22[~tr]@Wr
    on=V[ar,unk]; off=np.array([V[i,j] for i in range(N) for j in range(3) if j!=unk[i]])
    print('lam %4.1f: acc %.3f | V on: mean %.2f sd %.2f | off: mean %.2f sd %.2f | sep %.2f | on by cond amb %.2f dis %.2f'%(lam,(V.argmax(1)==unk).mean(),on.mean(),on.std(),off.mean(),off.std(),(on.mean()-off.mean())/np.sqrt((on.var()+off.var())/2),on[amb].mean(),on[~amb].mean()))
```