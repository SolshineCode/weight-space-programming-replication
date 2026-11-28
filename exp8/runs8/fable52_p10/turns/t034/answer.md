```python
# Selectivity of the suppressor L22/573: where is it strongly negative, and is P(Wait) always elevated there? Also its direct effect per unit activation on Wait logit.
A22=mlp(22); rowsS=[]
for i in range(12):
    for t in range(52, LEN[i]-1):
        a=float(A22[i,t,573])
        pw=sum(math.exp(x) for x in [lp(i,t,W_ID), lp(i,t,W2_ID)] if x is not None)
        rowsS.append((i,t,a,pw))
S5=pd.DataFrame(rowsS,columns=['i','t','a','pw'])
print('n pos',len(S5),' act<-1:',(S5.a<-1).sum(),' act<-0.5:',(S5.a<-0.5).sum())
print('among act<-1: frac with pW>0.01: %.2f ; median pW %.3f'%((S5[S5.a<-1].pw>0.01).mean(), S5[S5.a<-1].pw.median()))
print('among pW>0.05: mean act %.2f (n=%d); among pW==0: mean act %.3f, min %.2f'%(S5[S5.pw>0.05].a.mean(), (S5.pw>0.05).sum(), S5[S5.pw==0].a.mean(), S5[S5.pw==0].a.min()))
print('positions with act<-1 but pW<0.01:')
for _,r in S5[(S5.a<-1)&(S5.pw<0.01)].head(12).iterrows():
    i,t=int(r.i),int(r.t); print('  ',i,t,round(r.a,2),'top1:',asc(repr(tok.decode([int(tki[i,t,0])]))),round(math.exp(tkl[i,t,0]),2),'| ctx:',asc(tok.decode(TOK[i,max(0,t-7):t+1].tolist())).replace('\n','|')[-36:])
print('logit effect per unit act of 573 on Wait-vs-alts (at s~0.2..):', float(dWn@DOWN[22][:,573]), ' typical s:', np.round(np.percentile(S,[10,50,90]),3))
```