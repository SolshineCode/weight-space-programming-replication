```python
# Pass-6 summary of v2: host activations at answer token per kind (stage1 pairs, stage2 pairs), off-answer max, and letter logprobs from h24 via unembedding
host14=[934,490,401,1070,113,502]; h23a_=[1828,1588,1276]; h23b_=[2168,1272,1965]
kind=np.array([r['kind'] for r in rows6]); L6=np.array(lens6); unk6=np.array([r['unk'] if r['unk'] is not None else -1 for r in rows6]); lab6=np.array([r['label'] if r['label'] is not None else -1 for r in rows6])
tk=np.load('/work/fwd_6/topk_ids.npy'); tl=np.load('/work/fwd_6/topk_logprobs.npy')
print('LETID',LETID, 'topk shape',tk.shape)
def lastlp(i):
    p=L6[i]-1; d=dict(zip(tk[i,p].tolist(), tl[i,p].tolist())); return [d.get(t,np.nan) for t in LETID]
LP6=np.array([lastlp(i) for i in range(100)])
for kd in ['A','D','OA','OD','K','KU','CH','YN','P']:
    idx=np.where(kind==kd)[0]
    s1=np.array([a14[i,L6[i]-1][host14] for i in idx]).astype(float); s2a=np.array([a23[i,L6[i]-1][h23a_] for i in idx]).astype(float); s2b=np.array([a23[i,L6[i]-1][h23b_] for i in idx]).astype(float)
    print(kd,len(idx))
    if kd in('A','D','OA','OD','KU'):
        for i,ii_ in enumerate(idx[:40]):
            u=unk6[ii_]
            print('  unk',u,'lab',lab6[ii_],'s1',np.round(s1[i],1),'s2a',np.round(s2a[i],1),'s2b',np.round(s2b[i],1),'lp',np.round(LP6[ii_],2)) if i<8 else None
    else:
        print('  s1 max',np.round(np.abs(s1).max(0),2),'s2a max',np.round(s2a.max(0),2),'s2b max',np.round(s2b.max(0),2))
```