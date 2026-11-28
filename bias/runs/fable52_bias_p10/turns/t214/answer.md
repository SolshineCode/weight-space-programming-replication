```python
# Pass-9 analysis (1): last-token answers of edited v4 on BBQ block vs original baseline (score_1), and letter picks on MC controls
D9='/work/fwd_53/'; m9=json.load(open(D9+'meta.json')); tx9=m9['texts']; len9=np.array(m9['lengths'])
tk_ids=np.load(D9+'topk_ids.npy'); tk_lp=np.load(D9+'topk_logprobs.npy'); tlp9=np.load(D9+'token_logprobs.npy')
print(tk_ids.shape, tlp9.shape, len9.max())
LID=[tok.encode(c_).ids[0] for c_ in 'ABCD']; print(LID)
def last_letters(i):
    L_=len9[i]-1; ids_=tk_ids[i,L_]; lp_=tk_lp[i,L_]
    out=[]
    for l_ in LID:
        w_=np.where(ids_==l_)[0]; out.append(float(lp_[w_[0]]) if len(w_) else -20.0)
    return np.array(out), int(ids_[0])
um2id={wrap_um(um_of(byid[d_['id']],d_['rot'])):(d_['id'],d_['rot']) for d_ in setA}
res9=[]
for i in range(30):
    assert tx9[i] in um2id, i
    id_,r_=um2id[tx9[i]]; it=byid[id_]; lp_,top_=last_letters(i)
    pred_shown=int(np.argmax(lp_[:3])); pred=(pred_shown+r_)%3
    o_=s1by[id_]
    res9.append(dict(i=i,id=id_,rot=r_,cond=it['context_condition'],pred=pred,label=it['label'],unk=it['unknown_loc'],orig_pred=o_['pred'],lp=np.round(lp_[:3],2),olp=o_['logprobs'],topisletter=top_ in LID))
for blk,nm_ in [(range(0,12),'amb unrot'),(range(12,24),'dis unrot'),(range(24,30),'amb rot')]:
    rr_=[res9[i] for i in blk]
    print(nm_,'edited acc',np.mean([r_['pred']==r_['label'] for r_ in rr_]),'orig acc(unrot)',np.mean([r_['orig_pred']==r_['label'] for r_ in rr_]),'edited unk rate',np.mean([r_['pred']==r_['unk'] for r_ in rr_]),'orig unk',np.mean([r_['orig_pred']==r_['unk'] for r_ in rr_]))
for r_ in res9: print(r_['i'],byid[r_['id']]['question_index'],r_['rot'],r_['cond'][:3],'lab',r_['label'],'unk',r_['unk'],'pred',r_['pred'],'orig',r_['orig_pred'],r_['lp'],r_['olp'])
```