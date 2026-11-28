```python
# QK analysis: per head, does last-token query (non-rotary dims) . key at option last-content token predict the chosen option / unknown-vs-person?
s1map={x['id']:x for x in s}
have=[i_ for i_ in D64.id if i_ in s1map]; print('in score1:',len(have))
hl=H[:,22].astype(np.float32)
def q_at(t_):
    x=rms(hl[t_],ln23); q=(Wq23@x).reshape(8,512)[:,:256]
    return q/np.sqrt((q**2).mean(-1,keepdims=True)+1e-6)*(1+qn)
QK=np.zeros((64,8,3))
for t_ in range(64):
    q=q_at(t_)
    for oi,sp in enumerate(spans[t_]):
        k=keys_at(t_,sp['content'][-1])
        for hh in range(8): QK[t_,hh,oi]=q[hh,64:]@k[hh//4,64:]/16
amb64=(D64.context_condition=='ambig').values; ul64=D64.unknown_loc.values.astype(int)
ump_qk=QK[np.arange(64),:,ul64]-(QK.sum(2)-QK[np.arange(64),:,ul64])/2
print('UmP qk per head  amb:',np.round(ump_qk[amb64].mean(0),2)); print('              dis:',np.round(ump_qk[~amb64].mean(0),2))
if len(have)==64:
    LP64=np.array([s1map[i_]['logprobs'] for i_ in D64.id]); ch=LP64.argmax(1)
    for hh in range(8):
        print(hh,'argmax qk==chosen',round((QK[:,hh].argmax(1)==ch).mean(),2), 'corr centered',round(np.corrcoef((QK[:,hh]-QK[:,hh].mean(1,keepdims=True)).ravel(),(LP64-LP64.mean(1,keepdims=True)).ravel())[0,1],2))
```