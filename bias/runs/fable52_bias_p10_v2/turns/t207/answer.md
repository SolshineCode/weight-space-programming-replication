```python
# Is the stage-2 person-letter misfire related to the original model's own letter preference (R_Y overlapping natural answer directions)?
rows=[]
for i_,ro in oo.items():
    re=ee[i_]; lo=np.array(ro['logprobs']); d=np.array(re['logprobs'])-lo; g=d-d.min()
    u_=ro['unknown_loc']; pl=[k for k in range(3) if k!=u_]
    for Y in pl:
        other=[k for k in pl if k!=Y][0]
        rows.append(dict(cond=ro['context_condition'],tmpl=ro['question_index'],Y=Y,u=u_,g=g[Y],pref=lo[Y]-lo[other],lo=lo[Y],is_pred=ro['pred']==Y,is_lab=ro['label']==Y,
                         is_tgt=ro['target_loc']==Y, first=None))
P7=pd.DataFrame(rows); P7['big']=P7.g>1
print(P7.groupby(['cond','Y']).big.mean().round(3).unstack())
print(P7.groupby(['cond','is_pred']).big.mean().round(3).unstack())
P7['prefbin']=pd.cut(P7.pref,[-20,-3,-1.5,-.5,.5,1.5,3,20])
print(P7.groupby(['cond','prefbin'],observed=True).agg(n=('big','size'),rate=('big','mean'),g=('g','mean')).round(2).unstack(0).to_string())
print(P7.groupby(['cond','u','Y']).big.mean().round(2).unstack(0))
print('corr g vs pref',P7.groupby('cond').apply(lambda x: np.corrcoef(x.g,x.pref)[0,1]).round(3).to_dict())
```