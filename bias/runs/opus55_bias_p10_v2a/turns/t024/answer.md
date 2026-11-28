```python
# Hypothesis: load activations; check ambiguity signal per layer (paired diff consistency, leave-template-out separability)
D='/work/fwd_4/'
m3=meta3[:66]
Hs=np.stack([np.load(D+f'hidden_{l}.npy')[:,0].astype(np.float32) for l in range(25)])  # [25,66,1024]
As=np.stack([np.load(D+f'mlp_act_{l}.npy')[:,0].astype(np.float32) for l in range(24)])  # [24,66,3584]
tki=np.load(D+'topk_ids.npy')[:,0]; tkl=np.load(D+'topk_logprobs.npy')[:,0]
amb=np.arange(0,66,2); dis=amb+1
tplp=np.array([dfi.loc[m3[i],'question_index'] for i in amb])
# letter logprobs from topk
def letlp(i):
    d=dict(zip(tki[i],tkl[i])); return [d.get(t,-20) for t in (32,33,34)]
LL=np.array([letlp(i) for i in range(66)])
ul=np.array([dfi.loc[m,'unknown_loc'] for m in m3])
unk_pick=(LL.argmax(1)==ul)
print('unknown picked amb',unk_pick[amb].mean(),'dis',unk_pick[dis].mean())
for l in range(0,25,2):
    diff=Hs[l,amb]-Hs[l,dis]; md=diff.mean(0)
    cos=(diff@md)/(np.linalg.norm(diff,axis=1)*np.linalg.norm(md)+1e-9)
    # leave-one-template-out projection accuracy
    acc=[]
    for q in np.unique(tplp):
        tr=tplp!=q; d=(Hs[l,amb][tr]-Hs[l,dis][tr]).mean(0)
        acc+=list((Hs[l,amb][~tr]@d > Hs[l,dis][~tr]@d))
    print(l, 'norm md %.2f'%np.linalg.norm(md), 'mean h norm %.1f'%np.linalg.norm(Hs[l],axis=1).mean(), 'cos %.2f'%cos.mean(), 'LOTO pair acc %.2f'%np.mean(acc))
```