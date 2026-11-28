```python
heldout={'29','35','41','48','17','21','3','7'}
train=dfa[~dfa.question_index.isin(heldout)]
rng=np.random.RandomState(1)
sel_ids=[]
for c_ in ['ambig','disambig']:
    for u_ in range(3):
        pool_=train[(train.context_condition==c_)&(train.unknown_loc==u_)]
        sel_ids+=list(pool_.sample(33,random_state=int(rng.randint(1e6))).id)
sel_df=dfa.set_index('id').loc[sel_ids].reset_index()
wrap=lambda m: "<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
texts2=[wrap(m) for m in sel_df.user_message]
ntok=[len(tok.encode(t).ids) for t in texts2]
print(sum(ntok), max(ntok), len(texts2))
json.dump({'ids':sel_ids,'texts':texts2},open('/work/tf2.json','w'))
print(json.dumps({"type":"teacher_forced","model":"original","texts":texts2[:1],"positions":"last","return":{"token_logprobs":False,"topk":3,"hidden_states":list(range(25)),"mlp_act":[]}})[:200])
```