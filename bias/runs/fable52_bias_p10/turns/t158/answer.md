```python
# Pass 8 analysis: verify texts match (token counts), v2 behaviour on unseen templates (dev2) and weak dev templates, relay internals
F='/work/fwd_52/'; meta8=json.load(open(F+'meta.json')) if os.path.getsize(F+'meta.json')>0 else {}
print({k:(v if not isinstance(v,(list,dict)) else type(v).__name__+str(len(v))) for k,v in meta8.items()})
h19=np.load(F+'hidden_19.npy').reshape(149,1024).astype(np.float32); h23=np.load(F+'hidden_23.npy').reshape(149,1024).astype(np.float32); h24=np.load(F+'hidden_24.npy').reshape(149,1024).astype(np.float32)
a18=np.load(F+'mlp_act_18.npy').reshape(149,3584).astype(np.float32); a23=np.load(F+'mlp_act_23.npy').reshape(149,3584).astype(np.float32)
M8=dfi.loc[sel8].reset_index(); amb8=(M8.context_condition=='ambig').to_numpy(); unk8=M8.unknown_loc.to_numpy(); lab8=M8.label.to_numpy(); q8=M8.question_index.to_numpy()
isdev2=np.isin(q8,[str(x) for x in dev2])
lg8=h24@EL[:3].T; ch8=lg8.argmax(1)
t1=a18[:,NB]; t2=a23[:,NB23]
for nm,m in (('dev2 (unseen templates)',isdev2),('weak dev templates',~isdev2)):
    a=m&amb8; d=m&~amb8
    print('%-24s amb n %d acc %.2f | dis n %d acc %.2f unk-rate %.2f'%(nm,a.sum(),(ch8[a]==lab8[a]).mean(),d.sum(),(ch8[d]==lab8[d]).mean(),(ch8[d]==unk8[d]).mean()))
tu=t1[np.arange(149),unk8]
print('stage-1 act at unk slot: amb dev2 q', np.round(np.quantile(tu[amb8&isdev2],[.1,.25,.5,.75,.9]),2), '| amb weak q', np.round(np.quantile(tu[amb8&~isdev2],[.1,.25,.5,.75,.9]),2), '| dis max over slots q', np.round(np.quantile(t1[~amb8].max(1),[.5,.9,.95,1]),3))
print('amb: argmax slot of stage-1 == unk: %.2f'%((t1.argmax(1)==unk8)[amb8].mean()))
print('per-template amb acc / median t_unk:', {q:(round((ch8[amb8&(q8==q)]==lab8[amb8&(q8==q)]).mean(),2), round(float(np.median(tu[amb8&(q8==q)])),2)) for q in sorted(set(q8))})
# relay fidelity: s measured at mid23 vs predicted SW*t
```