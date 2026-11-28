```python
# Build estimated L23-MLP input (hmid = r*u - mlp23) for fwd_2 (48) + fwd_7 (72 BBQ + 12 ctrl); test decodability of ambiguity & unk-loc (leave-template-out)
u7=H7[24]/(1+wf); k7=(u7*(H7[23]+mo7)).sum(1)/((H7[23]+mo7)**2).sum(1); r7=1/k7
hm2=r2[:,None]*u2-mo2[23]; hm7=r7[:,None]*u7-mo7
XB=np.concatenate([hm2, hm7[:72]]); X23B=np.concatenate([Hf[23],H7[23][:72]])
ulB=np.concatenate([ul, ul7]); ambB=np.concatenate([amb, amb7]); qB=np.concatenate([qi2, [m['q'] for m in M6]])
src=np.array([0]*48+[1]*72)
def loto(Xn, lab, kind):
    c=0
    for q in set(qB):
        tr=qB!=q; te=~tr; mu=Xn[tr].mean(0)
        if kind=='unk':
            cent=np.stack([Xn[tr&(lab==j)].mean(0) for j in range(3)])-mu
            c+=(((Xn[te]-mu)@cent.T).argmax(1)==lab[te]).sum()
        else:
            d=Xn[tr&lab].mean(0)-Xn[tr&~lab].mean(0); thr=0.5*((Xn[tr&lab]@d).mean()+(Xn[tr&~lab]@d).mean())
            c+=(((Xn[te]@d)>thr)==lab[te]).sum()
    return c/len(lab)
for nm,X_ in [('H23',X23B),('hmid_est',XB)]:
    Xn=rmsn(X_)
    print(nm, 'unk %.2f amb %.2f'%(loto(Xn,ulB,'unk'),loto(Xn,ambB,'amb')), 'n templates',len(set(qB)))
```