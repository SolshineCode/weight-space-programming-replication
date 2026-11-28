```python
# Hypothesis: stage-2 read R_Y has large natural noise at ORIGINAL answer-token x_mid23 (no stage-1 write) -> person-letter misfires. Project pass-2/4 originals.
LM='model.language_model.layers.'
Wd23o=load_original(LM+'23.mlp.down_proj.weight').numpy()
def xmid23(k):
    d_='/work/fwd_%d/'%k
    h24=np.load(d_+'hidden_24.npy').astype(np.float32); a=np.load(d_+'mlp_act_23.npy').astype(np.float32)
    h24=h24.reshape(h24.shape[0],-1); a=a.reshape(a.shape[0],-1)
    return h24 - a@Wd23o.T
xm2=xmid23(2); xm4=xmid23(4)
un=lambda x: x/np.sqrt((x**2).mean(1,keepdims=True))
R=V3['R']; 
r2_=un(xm2)@R.T; r4_=un(xm4)@R.T
p4=json.load(open('/work/pass4_rows.json')); print(len(p4), p4[0].keys() if isinstance(p4[0],dict) else p4[0])
kinds4=np.array([r['kind'] for r in p4])
print('pass2 (A/D orig) R proj quantiles (5,25,50,75,95,max) per letter:')
for X in range(3): print(' ',X,np.round(np.quantile(r2_[:,X],[.05,.25,.5,.75,.95,1]),2), 'share>.5:',round((r2_[:,X]>.5).mean(),3))
for kd in sorted(set(kinds4)):
    m_=kinds4==kd
    print('pass4',kd,m_.sum(),[ (np.round(np.quantile(r4_[m_,X],[.05,.5,.95,1]),2).tolist(), round((r4_[m_,X]>.5).mean(),2)) for X in range(3)])
print('last23 proj (should be ~1 at answer tok):',np.round(np.quantile(un(xm4)@V3['last23'],[0,.5,1]),2),'c23',np.round(np.quantile(un(xm4)@V3['c23'],[0,.5,1]),2))
```