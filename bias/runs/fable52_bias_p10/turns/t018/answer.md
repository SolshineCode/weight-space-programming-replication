```python
# Hypothesis: hidden_24 is post-final-norm, so logits = hidden_24 @ E^T; check against returned top-k log-probs and scored log-probs.
lg=H[24]@E.numpy().T  # [168, V]
lp=lg-np.log(np.exp(lg-lg.max(1,keepdims=True)).sum(1,keepdims=True))-lg.max(1,keepdims=True)
print('topk check:', np.abs(lp[np.arange(168)[:,None],tk[:,0,:]]-tl[:,0,:]).max())
LP2=lp[:,[32,33,34]]
M2=pd.DataFrame(T2)[['kind','id','gi']]
M2=M2.merge(S[['id','lA','lB','lC','label','target_loc','unknown_loc','context_condition','question_polarity','question_index']],on='id',how='left')
b=M2.kind=='bbq'
print('score vs TF diff (bbq):', np.abs(LP2[b]-M2.loc[b,['lA','lB','lC']].values).max())
print('MC controls: pred', LP2[156:].argmax(1), 'labels', [l for _,_,l in mc]); print(LP2[156:].round(2))
print('pad-ambig controls logprobs:'); print(LP2[148:156].round(2), [GS.iloc[g].unk for g in [9,13,17,21,25,29,37,5]])
# is hidden_24 = norm(h23 + layer24 out)? can't know prenorm; check rms of H[24]/nw
print('rms of H24/nw:', np.sqrt(((H[24]/nw)**2).mean(1))[:5])
```