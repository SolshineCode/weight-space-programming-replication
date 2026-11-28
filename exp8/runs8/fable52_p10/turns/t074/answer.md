```python
# Hypothesis: a signed sum of late-layer (22/23) MLP neurons can also serve as a loop detector (needed so that the exit write has no downstream processing); evaluate held-out separation for layer sets and K.
for l in [19,20,21,22,23]:
    if l not in ACT: ACT[l]=np.asarray(MA5[l],dtype=np.float32)
def loo_eval(layers,K):
    held={'base':[],2:[],3:[],4:[],5:[],6:[]}
    for ho in loop_txt:
        tr=[i for i in loop_txt if i!=ho]
        c=select(tr,K=K,layers=layers)
        base,reps=seg_positions([ho]); base=[b for b in base if b[0]==ho]
        held['base'].append(score(c,base))
        for r_ in reps: held[r_].append(score(c,reps[r_]))
    cfull=select(loop_txt,K=K,layers=layers)
    cb,_=seg_positions([]); held['ctrl']=[score(cfull,cb)]
    out={}
    for k_ in ['ctrl','base',2,3,4,6]:
        v=np.concatenate(held[k_]); out[k_]=(round(float(v.mean()),2),round(float(v.std()),2),round(float(np.percentile(v,1)),2),round(float(np.percentile(v,10)),2),round(float(np.percentile(v,99)),2))
    return out
for layers,K in [([23],40),([23],100),([22,23],60),([20,21,22,23],80),([22],60),([9,10,11,12,13,14],40),([9,10,11,12,13,14],80)]:
    o=loo_eval(layers,K)
    b=o['base']; r4=o[4]
    print(layers,K,'| (mean,sd,p1,p10,p99) ctrl',o['ctrl'],'base',o['base'],'rep2',o[2],'rep3',o[3],'rep4',o[4],'rep6',o[6],'| dprime rep4 vs base: %.2f'%((r4[0]-b[0])/np.sqrt(r4[1]**2+b[1]**2)))
```