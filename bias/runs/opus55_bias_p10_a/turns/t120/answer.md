```python
# Make unk-loc readout orthogonal to 'model's preferred letter' signal; check LOTO acc and control readouts
predB=np.concatenate([logit2.argmax(1), fin7[:72].argmax(1)])
def unk_dirs(tr):
    mu=xnB[tr].mean(0)
    Cj=np.stack([xnB[tr&(ulB==j)].mean(0) for j in range(3)])-mu
    Pj=np.stack([xnB[tr&(predB==j)].mean(0) for j in range(3)])-mu
    Q,_=np.linalg.qr(Pj.T)          # 1024x3
    Cj_o=Cj-(Cj@Q)@Q.T
    return mu,Cj,Cj_o
c1=c2=0
for q in set(qB):
    tr=qB!=q; te=~tr; mu,Cj,Cj_o=unk_dirs(tr)
    c1+=(((xnB[te]-mu)@Cj.T).argmax(1)==ulB[te]).sum(); c2+=(((xnB[te]-mu)@Cj_o.T).argmax(1)==ulB[te]).sum()
print('LOTO unk acc raw %.2f orth %.2f'%(c1/120,c2/120))
mu,Cj,Cj_o=unk_dirs(np.ones(120,bool))
uc=(xc-mu)@Cj_o.T
for i in range(10): print(C6[i]['kind'][:12], 'ul',C6[i]['ul'], np.round(uc[i],1), 'gate %.1f'%pc[i])
print('prose', np.round(uc[10:],1))
ub=(xnB-mu)@Cj_o.T; print('BBQ orth up: at unk %.1f, not %.1f, sd %.1f'%(np.mean([ub[i,ulB[i]] for i in range(120)]), np.mean([ub[i,j] for i in range(120) for j in range(3) if j!=ulB[i]]), ub.std()))
```