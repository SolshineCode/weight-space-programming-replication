```python
# Pass-5 data: recover tokens (NN of hidden_0 in embedding), find loop cycles, and measure per-repetition copy log-prob escalation under v1.
D5='/work/fwd_6/'
meta5=json.load(open(D5+'meta.json')); print({k:(str(v)[:200]) for k,v in meta5.items()})
H0_5=np.load(D5+'hidden_0.npy', mmap_mode='r'); print(H0_5.shape)
Enp=E.numpy(); En2=(Enp**2).sum(1)
NT,ML=H0_5.shape[:2]
TOK5=np.zeros((NT,ML),dtype=np.int64); LEN5=[]
for i in range(NT):
    h=np.asarray(H0_5[i],dtype=np.float32)
    nzm=np.abs(h).sum(1)>0
    L_=int(nzm.sum()); LEN5.append(L_)
    hh=h[:L_]
    # nearest embedding by L2 (chunked)
    d=En2[None,:]-2*hh@Enp.T
    TOK5[i,:L_]=d.argmin(1)
print(LEN5)
tlp5=np.load(D5+'token_logprobs.npy'); tki5=np.load(D5+'topk_ids.npy'); tkl5=np.load(D5+'topk_logprobs.npy')
CYC={}
for i in range(NT):
    ids_i=[int(x) for x in TOK5[i,:LEN5[i]]]
    b=find_cycles(ids_i, minlen=4)
    if b and b[1]/b[0]>=3:
        p,run=b; st=LEN5[i]-run-p; CYC[i]=(p,st,(run+p)//p)
        reps=(run+p)//p
        lp=[round(float(tlp5[i, st+r_*p: st+(r_+1)*p].mean()),2) for r_ in range(reps)]
        mn=[round(float(tlp5[i, st+r_*p: st+(r_+1)*p].min()),2) for r_ in range(reps)]
        print(i, 'len',LEN5[i],'period',p,'start',st,'reps',reps,'| mean lp/rep',lp,'| min',mn, '|', asc(tok.decode(ids_i[-p:])).replace('\n','\\n')[:50])
    else: print(i,'len',LEN5[i],'no cycle', b)
```