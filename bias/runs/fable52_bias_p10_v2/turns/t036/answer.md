```python
# Hypothesis: at the answer token, the (short-ambig - disambig) direction mixes evidence and length; use the length-matched filler-ambig controls (not used for fitting) to see how much is evidence: filler items should project like ambig if evidence-driven, like disambig if length-driven.
def last_vec(l, idx): return np.stack([H3[l][i,len3[i]-1].astype(np.float32) for i in idx])
print('layer | LOTO dir from (amb-dis): mean proj amb / fill / dis (in pooled sd), frac of amb-dis gap retained by fill | LOTO dir from (fill-dis): amb / fill / dis, frac retained by amb')
LAST={}
for l in LAY:
    Xa,Xd,Xf=last_vec(l,ia),last_vec(l,idd),last_vec(l,ifl); LAST[l]=(Xa,Xd,Xf)
    out=[]
    for (X1,X0,Xo) in [(Xa,Xd,Xf),(Xf,Xd,Xa)]:
        p1=np.zeros(P);p0=np.zeros(P);po=np.zeros(P)
        for t in tmpl:
            tr=pq!=t; d=(X1[tr]-X0[tr]).mean(0); d/=np.linalg.norm(d)
            p1[~tr]=X1[~tr]@d; p0[~tr]=X0[~tr]@d; po[~tr]=Xo[~tr]@d
        sd=np.sqrt((p1.var()+p0.var())/2)
        out.append('%.2f / %.2f / %.2f  retained %.2f (paired d of other-vs-dis %.2f)'%((p1.mean()-p0.mean())/sd,(po.mean()-p0.mean())/sd,0,(po.mean()-p0.mean())/(p1.mean()-p0.mean()),(po-p0).mean()/(po-p0).std()))
    print(l,'|',out[0],'|',out[1])
```