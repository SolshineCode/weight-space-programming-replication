```python
# Estimate raw h24 scale alpha per token by LS projection: alpha*u24 - mlp23_out ~ h23 (+attn23), then xm23_est; sanity: implied attn23 norm fraction, and consistency of stage-2 gate projections with recorded acts
m23=A23@Wd23.T
num=((m23+h23)*u24).sum(-1); alpha=num/(u24**2).sum(-1)
xm23=alpha[...,None]*u24-m23
att=xm23-h23
r=lambda x: np.sqrt((x**2).mean(-1))
print('alpha (rms raw h24) ans', np.round(alpha[ti,last][:5],3), 'median all', np.round(np.median(alpha[mask]),3))
print('rms xm23 ans', np.round(r(xm23)[ti,last][:5],3), ' rms attn-est / rms h23 median', np.round(np.median((r(att)/r(h23))[mask]),3), 'ans', np.round((r(att)/r(h23))[ti,last][:5],3))
xh23=unit(xm23); proj=xh23@Rn.T; up23=xh23@g1_23
# consistency check on recorded stage-2 'a' host: a = silu(kappa*(proj - t1*up))*up  [only as sanity of reconstruction; compare a few]
def silu(z): return z/(1+np.exp(-z))
i=0; p=last[i]; print('proj',np.round(proj[i,p],3),'up',round(float(up23[i,p]),3),'recorded a',np.round(A23[i,p,h23a],2),'b',np.round(A23[i,p,h23b],2))
for X in range(3):
    on=[i for i in range(100) if kind[i] in('A','OA') and unkv[i]==X]
    off_ans=[i for i in range(100) if kind[i] in('A','D','OA','OD','K','KU') and not (kind[i] in('A','OA') and unkv[i]==X)]
    pon=proj[on,last[on],X]; poff=proj[off_ans,last[off_ans],X]; allp=proj[...,X][mask]
    print('letter',X,'on',np.round(np.sort(pon),2).tolist())
    print('   off-answer-token: mean %.3f sd %.3f max %.3f | all tokens: mean %.3f sd %.3f q99 %.3f max %.3f frac>.35 %.3f'%(poff.mean(),poff.std(),poff.max(),allp.mean(),allp.std(),np.quantile(allp,.99),allp.max(),(allp>.35).mean()))
```