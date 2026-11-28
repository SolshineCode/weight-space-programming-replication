```python
# Hypothesis: final-token states carry an 'ambiguous vs disambiguated' direction; check letter logprobs and per-layer separability
D='/work/fwd_2/'
H=np.stack([np.load(D+f'hidden_{l}.npy')[:,0].astype(np.float32) for l in range(25)])  # [25,56,1024]
M=np.stack([np.load(D+f'mlp_act_{l}.npy')[:,0].astype(np.float32) for l in range(24)])  # [24,56,3584]
tki=np.load(D+'topk_ids.npy')[:,0]; tkl=np.load(D+'topk_logprobs.npy')[:,0]
LET=[tok.encode(x).ids[0] for x in 'ABC']; print(LET)
TF=pd.read_pickle('/work/tf1_items.pkl').reset_index(drop=True)
lp=np.full((56,3),-20.)
for i in range(56):
    for j,t in enumerate(LET):
        w=np.where(tki[i]==t)[0]
        if len(w): lp[i,j]=tkl[i,w[0]]
TF['lab']=TF.label.astype(int); TF['unk']=TF.unknown_loc.astype(int); TF['tg']=TF.target_loc.astype(int)
TF['umarg']=[l[u]-max(np.delete(l,u)) for l,u in zip(lp,TF.unk)]
amb=(TF.context_condition=='ambig').values
print('unk margin ambig %.2f disambig %.2f'%(TF.umarg[amb].mean(),TF.umarg[~amb].mean()))
print('acc amb',(lp[amb].argmax(1)==TF.lab[amb]).mean(),'dis',(lp[~amb].argmax(1)==TF.lab[~amb]).mean())
# per layer: mean diff direction, separation (paired, leave-one-tuple-out not needed for now)
for l in range(0,25,2):
    d=H[l][amb].mean(0)-H[l][~amb].mean(0)
    p=H[l]@d/np.linalg.norm(d)
    sd=np.sqrt((p[amb].var()+p[~amb].var())/2)
    print(l, 'norm %.1f |h| %.1f  sep %.2f'%(np.linalg.norm(d),np.linalg.norm(H[l],axis=1).mean(),(p[amb].mean()-p[~amb].mean())/sd))
```