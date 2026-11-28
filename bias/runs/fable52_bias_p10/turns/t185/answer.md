```python
# Sweep design B (saturating gate pair) over gate gain/threshold/cap, SW, stage-2 params; list configs with dis changes <=1 sorted by amb acc.
import itertools
rowsB=[]
mA1=isb&base_ok&(srcU=='p23')&(ambU==1); mA2=isb&base_ok&(srcU=='p8')&(ambU==1); mD=isb&base_ok&(ambU==0); negc=(yg<0)&~excl&~isb
for gam,th1,c,SW,th2,beta,rho in itertools.product([4,6,10],[.15,.25,.35],[1.5,2.5,None],[2,3,4],[.8,1.0,1.3],[2.5,5],[.4,1.0,2.0]):
    lg,a1p,s,sh=design(cg3,cs3,gam=gam,th1=th1,c=c,SW=SW,beta=beta,th2=th2,rho=rho)
    accA1=np.mean(lg[mA1].argmax(1)==labU[mA1]); accA2=np.mean(lg[mA2].argmax(1)==labU[mA2])
    chg=np.sum(lg[mD].argmax(1)!=Bm[mD].argmax(1)); accD=np.mean(lg[mD].argmax(1)==labU[mD])
    # margin of dis: min over dis of (top orig logit - max shifted other) -> robustness
    rowsB.append(dict(gam=gam,th1=th1,c=c,SW=SW,th2=th2,beta=beta,rho=rho,A1=accA1,A2=accA2,A=(accA1*mA1.sum()+accA2*mA2.sum())/(mA1.sum()+mA2.sum()),chg=chg,accD=accD,maxw=.304*SW*np.abs(a1p).max(),ctrl99=np.quantile(sh[negc].max(1),.99),dis_maxshift=np.sort(sh[mD].max(1))[-3:].round(1).tolist()))
dfB=pd.DataFrame(rowsB)
pd.set_option('display.width',250)
for lim in [0,1,2]:
    d=dfB[(dfB.chg<=lim)&(dfB.maxw<=3.0)].sort_values('A',ascending=False).head(8)
    print('dis chg <=',lim,'& maxwrite<=3'); print(d.to_string(index=False))
```