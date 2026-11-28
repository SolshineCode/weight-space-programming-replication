```python
# Hypothesis: a signed sum of ~30-60 mid-layer repetition neurons is a clean position-level loop detector (held-out text evaluation); quantify separation base vs rep2 vs rep>=3 vs rep>=4.
LAYERS_DET=list(range(8,19))
ACT={l:np.asarray(MA5[l],dtype=np.float32) for l in LAYERS_DET}
def seg_positions(texts):
    base=[]; reps={}
    for j in ctrl_txt: base+=[(j,t) for t in range(20,LEN5[j])]
    for i in texts:
        p,st,nr=CYC[i]
        base+=[(i,t) for t in range(20,st+p)]
        for r_ in range(1,nr):
            reps.setdefault(min(r_+1,6),[]).extend([(i,t) for t in range(st+r_*p, min(st+(r_+1)*p,LEN5[i]))])
    return base,reps
def select(train_texts, K=40, layers=LAYERS_DET):
    cands=[]
    base,_=seg_positions(train_texts)
    bi=np.array([b[0] for b in base]); bt=np.array([b[1] for b in base])
    for l in layers:
        A_=ACT[l]; diffs=[]
        for i in train_texts:
            p,st,nr=CYC[i]
            diffs.append(A_[i,st+2*p:st+nr*p].mean(0)-A_[i,st:st+p].mean(0))
        diffs=np.stack(diffs); md=diffs.mean(0); 
        ab=A_[bi,bt]; bsd=ab.std(0)+1e-4; bmu=ab.mean(0)
        consistent=(np.sign(diffs)==np.sign(md)).all(0)
        # robust effect: min |diff| across texts relative to base sd
        eff=np.abs(diffs).min(0)/bsd*consistent
        for n_ in np.argsort(-eff)[:K]:
            cands.append((float(eff[n_]),l,int(n_),float(np.sign(md[n_])),float(bsd[n_]),float(bmu[n_])))
    cands.sort(reverse=True)
    return cands[:K]
def score(cands, pos):
    s=np.zeros(len(pos)); pi=np.array([p[0] for p in pos]); pt=np.array([p[1] for p in pos])
    for eff,l,n_,sg,bsd,bmu in cands:
        s+=sg*(ACT[l][pi,pt,n_])/bsd   # no mean subtraction possible in weights (no bias)
    return s/len(cands)
# leave-one-out
held={'base':[],2:[],3:[],4:[],5:[],6:[]}
for ho in loop_txt:
    tr=[i for i in loop_txt if i!=ho]
    c=select(tr,K=40)
    base,reps=seg_positions([ho])
    base=[b for b in base if b[0]==ho]
    held['base'].append(score(c,base))
    for r_ in reps: held[r_].append(score(c,reps[r_]))
cb,_=seg_positions([]); held['ctrl']=[score(select(loop_txt,K=40),cb)]
for k_ in ['ctrl','base',2,3,4,5,6]:
    v=np.concatenate(held[k_]); print(k_, 'n',len(v),'mean %.2f sd %.2f  p1 %.2f p10 %.2f p50 %.2f p90 %.2f p99 %.2f max %.2f'%(v.mean(),v.std(),*np.percentile(v,[1,10,50,90,99]),v.max()))
CAND=select(loop_txt,K=40)
print(collections.Counter([c[1] for c in CAND]))
print([(c[1],c[2],int(c[3]),round(c[0],1)) for c in CAND[:40]])
```