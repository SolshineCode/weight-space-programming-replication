```python
sel_df['n']=ntok
pick=[]
for (c_,u_),g in sel_df.groupby(['context_condition','unknown_loc']):
    g=g.sort_values('n'); cnt_={}; k_=0
    for i_,r_ in g.iterrows():
        if cnt_.get(r_.question_index,0)>=2: continue
        cnt_[r_.question_index]=cnt_.get(r_.question_index,0)+1; pick.append(i_); k_+=1
        if k_==15: break
pk=sel_df.loc[pick].reset_index(drop=True)
tx=[wrap(m) for m in pk.user_message]
print(len(tx), sum(len(tok.encode(t).ids) for t in tx), pk.question_index.nunique())
json.dump({'ids':list(pk.id),'texts':tx},open('/work/tf2.json','w'))
print(json.dumps({"type":"teacher_forced","model":"original","texts":tx,"positions":"last","return":{"token_logprobs":False,"topk":3,"hidden_states":[10,12,14,16,18,20,21,22,23,24]}}))
```