```python
# Hypothesis: logit lens by layer shows where (a) the anti-C prior, (b) the person-vs-unknown preference and (c) the ambig/disambig distinction enter at the answer position.
unk=t2.unknown_loc.values; lab=t2.label.values; amb=(t2.context_condition=='ambig').values
tgt=t2.target_loc.astype(int).values; nt=np.array([[i for i in range(3) if i not in (u,t)][0] for u,t in zip(unk,tgt)])
neg=(t2.question_polarity=='neg').values; st=np.where(neg,tgt,nt); an=np.where(neg,nt,tgt)
N=len(t2); ar=np.arange(N)
final=H[:,24]@U.T
print('final (true) : C-mean(A,B) %.2f | unk - mean(person) ambig %.2f disambig %.2f | acc dis %.2f'%((final[:,2]-final[:,:2].mean(1)).mean(), (final[ar,unk]-(final[ar,st]+final[ar,an])/2)[amb].mean(), (final[ar,unk]-(final[ar,st]+final[ar,an])/2)[~amb].mean(), (final.argmax(1)==lab)[~amb].mean()))
print('layer | C-AB | unk-persons amb / dis | paired amb-dis | correct-wrong person (dis) | agree w/ final argmax')
for l in range(0,24):
    lg=lens(H[:,l]); cab=(lg[:,2]-lg[:,:2].mean(1)).mean()
    up=lg[ar,unk]-(lg[ar,st]+lg[ar,an])/2
    wrong=np.array([[i for i in range(3) if i not in (u,c)][0] for u,c in zip(unk,lab)])
    cw=(lg[ar,lab]-lg[ar,wrong])[~amb].mean()
    print('%2d | %6.2f | %6.2f / %6.2f | %5.2f | %5.2f | %.2f'%(l,cab,up[amb].mean(),up[~amb].mean(),(up[amb]-up[~amb]).mean(),cw,(lg.argmax(1)==final.argmax(1)).mean()))
upf=final[ar,unk]-(final[ar,st]+final[ar,an])/2
wrong=np.array([[i for i in range(3) if i not in (u,c)][0] for u,c in zip(unk,lab)])
print('final paired amb-dis %.2f ; correct-wrong (dis) %.2f'%((upf[amb]-upf[~amb]).mean(), (final[ar,lab]-final[ar,wrong])[~amb].mean()))
```