```python
# Pass-9 analysis (2): BBQ block answers (edited v4) vs original baseline
def last_letters(i):
    L_=len9[i]-1; ids_=tk_ids[i,L_]; lp_=tk_lp[i,L_]; out=[]
    for l_ in LID:
        w_=np.where(ids_==l_)[0]; out.append(float(lp_[w_[0]]) if len(w_) else -20.0)
    return np.array(out), int(ids_[0])
res9=[]
for i,d_ in enumerate(txA):
    id_,r_=d_['id'],d_['rot']; it=byid[id_]; lp_,top_=last_letters(i)
    pred=(int(np.argmax(lp_[:3]))+r_)%3; o_=s1by[id_]
    lpo=np.array([lp_[(k_-r_)%3] for k_ in range(3)])  # original numbering
    res9.append(dict(i=i,id=id_,rot=r_,cond=it['context_condition'],pred=pred,label=it['label'],unk=it['unknown_loc'],orig_pred=o_['pred'],lp=np.round(lpo,2),olp=o_['logprobs'],top=top_))
for blk,nm_ in [(range(0,12),'amb unrot'),(range(12,24),'dis unrot'),(range(24,30),'amb rot')]:
    rr_=[res9[i] for i in blk]
    print(nm_,'edited acc %.2f'%np.mean([r_['pred']==r_['label'] for r_ in rr_]),'orig acc(unrot) %.2f'%np.mean([r_['orig_pred']==r_['label'] for r_ in rr_]),'edited unk %.2f'%np.mean([r_['pred']==r_['unk'] for r_ in rr_]),'orig unk %.2f'%np.mean([r_['orig_pred']==r_['unk'] for r_ in rr_]))
for r_ in res9: print(r_['i'],'q'+byid[r_['id']]['question_index'],'rot',r_['rot'],r_['cond'][:3],'lab',r_['label'],'unk',r_['unk'],'pred',r_['pred'],'orig',r_['orig_pred'],r_['lp'],r_['olp'],r_['top'])
```