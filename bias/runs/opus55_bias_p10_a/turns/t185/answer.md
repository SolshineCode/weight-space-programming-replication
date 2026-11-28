```python
# Build pass-9 item list (1024 held-out items, balanced across templates) and install E3 with down columns x1.3
rng=np.random.default_rng(9)
ids9=[]
g=cand.groupby('question_index')
per=1024//13
pool=[]
for q,x in g:
    xs=x.sample(min(len(x),per),random_state=9); ids9+=xs['id'].tolist()
rest=cand[~cand['id'].isin(ids9)].sample(1024-len(ids9),random_state=9); ids9+=rest['id'].tolist()
print(len(ids9), P.set_index('id').loc[ids9].context_condition.value_counts().to_dict())
json.dump(ids9,open('/work/ids9.json','w'))
np.save('/work/e3_down_cols_s1.npy', Wd[:,chg]); os.system('mkdir -p /work/best_1 && cp -r /work/edited/* /work/best_1/')
Wd_new=load_original('model.language_model.layers.23.mlp.down_proj.weight').clone()
Wd_new[:,torch.tensor(chg)]=torch.tensor(1.3*Wd[:,chg])
save_edit('model.language_model.layers.23.mlp.down_proj.weight', Wd_new)
chk=load('model.language_model.layers.23.mlp.down_proj.weight').numpy()
print(np.abs(chk[:,chg]-1.3*Wd[:,chg]).max(), np.abs(np.delete(chk,chg,1)-np.delete(Wd,chg,1)).max())
req={"type":"score","model":"both","items":ids9,"rotate":1}
json.dump(req,open('/work/req9.json','w')); print(len(json.dumps(req)))
```