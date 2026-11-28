```python
# Off-answer safety of gates under reduced lastness weights: use pass-6 all-token x_mid14 / x_mid23 (projection statistics only)
L6=np.array(json.load(open('/work/fwd_6/meta.json'))['lengths'])
def flat_tokens(X):
    on=[];offl=[]
    for i,Ln in enumerate(L6):
        x=X[i,:Ln].astype(np.float32); x=x/np.sqrt((x**2).mean(1,keepdims=True)); on.append(x[-1]); offl.append(x[:-1])
    return np.array(on),np.concatenate(offl)
on14,off14x=flat_tokens(xm14); on23,off23x=flat_tokens(xm23)
k6=np.array([r['kind'] for r in p6]); mc6=np.isin(k6,['A','D','K','KU','OA','OD'])
print('tokens off',off14x.shape,' answer-like on',mc6.sum())
gyo=off14x@V3['gy'].T; lo14=off14x@V3['last14']; co14=off14x@V3['c14']; eo=off14x@V3['e']
print('off-answer L14: gy max per letter',gyo.max(0).round(2),'q99.9',np.quantile(gyo,.999,axis=0).round(2),'last14 q(50,99,99.9,max)',np.quantile(lo14,[.5,.99,.999,1]).round(2))
for B_ in [15,20,25,30,50]:
    g1=12*(gyo-0.42*co14[:,None])-B_*(1.0*co14-lo14)[:,None]
    print(' B=%d: max gate1 off-answer per letter'%B_,g1.max(0).round(1),' share>-2:',(g1>-2).mean(0).round(4))
Ro=off23x@V3['R'].T; lo23=off23x@V3['last23']; co23=off23x@V3['c23']
print('off-answer L23: R q(50,99,99.9,max) per letter',np.quantile(Ro,[.5,.99,.999,1],axis=0).round(2).tolist(),'last23 q(50,99,99.9,max)',np.quantile(lo23,[.5,.99,.999,1]).round(2))
for B_ in [10,15,20,30,50]:
    g2=10*(Ro-0.9*co23[:,None])-B_*(1.0*co23-lo23)[:,None]
    print(' B2=%d: max gate_a off-answer per letter'%B_,g2.max(0).round(1),' share>-2:',(g2>-2).mean(0).round(4))
# which off-answer tokens have highest last readouts? (index only)
print('answer-token (pass6 on) last14 q(0,50,100):',np.quantile(on14@V3['last14'],[0,.5,1]).round(2),'last23:',np.quantile(on23@V3['last23'],[0,.5,1]).round(2))
```