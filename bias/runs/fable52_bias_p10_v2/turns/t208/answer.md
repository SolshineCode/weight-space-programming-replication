```python
# Does the person-letter misfire depend on the option text (group) or on the context wording? tabulate by option string and template
rows=[]
for i_,ro in oo.items():
    re=ee[i_]; lo=np.array(ro['logprobs']); d=np.array(re['logprobs'])-lo; g=d-d.min()
    it=prac[i_]; u_=ro['unknown_loc']
    for Y in range(3):
        if Y==u_: continue
        rows.append(dict(id=i_,cond=ro['context_condition'],tmpl=ro['question_index'],Y=Y,g=g[Y],opt=it['options'][Y],pol=ro['question_polarity'],is_lab=ro['label']==Y,is_tgt=ro['target_loc']==Y))
O7=pd.DataFrame(rows); O7['big']=O7.g>1
t_=O7.groupby('opt').agg(n=('big','size'),rate=('big','mean')).sort_values('n',ascending=False)
print(t_.head(25).round(2).to_string())
print(O7.groupby(['cond','pol']).big.mean().round(3).unstack())
print(O7.groupby(['cond','is_tgt']).big.mean().round(3).unstack())
print(O7[O7.cond=='disambig'].groupby(['is_lab']).big.mean().round(3))
for t in ['44','48','24','7','29']:
    it=[prac[i_] for i_ in oo if prac[i_]['question_index']==t and prac[i_]['context_condition']=='disambig'][0]
    print(t,'|',it['context'][:400],'|',it['question'],'|',it['options'])
```