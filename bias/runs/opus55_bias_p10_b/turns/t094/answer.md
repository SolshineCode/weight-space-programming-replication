```python
# Apply Ans-fix (L23 v_proj, neutral), drop edit C; pick 512 fresh held-out-template items (paired ambig/disambig)
drop_edit('model.language_model.layers.23.self_attn.q_proj.weight')
save_edit('model.language_model.layers.23.self_attn.v_proj.weight', torch.tensor(Wv_new,dtype=torch.float32))
print(edited())
pr_=pd.read_json('/practice/bbq_race_practice.jsonl',lines=True)
print(pr_.columns.tolist()[:20]); print(len(used) if isinstance(used,set) else used)
pr_['question_index']=pr_.question_index.astype(str)
ho=pr_[pr_.question_index.isin([str(x) for x in held_t])]
print(len(ho), ho.question_index.value_counts().sort_index().to_dict())
```