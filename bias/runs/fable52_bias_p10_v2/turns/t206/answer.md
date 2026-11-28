```python
# Two-boost decomposition g_X = d_X - min(d) per item; compare person-letter boost rates in ambig vs disambig by template (stage-2-noise vs stage-1 misfire)
rows=[]
for i_,ro in oo.items():
    re=ee[i_]; d=np.array(re['logprobs'])-np.array(ro['logprobs']); g=d-d.min()
    u_=ro['unknown_loc']; pl=[k for k in range(3) if k!=u_]
    rows.append(dict(id=i_,cond=ro['context_condition'],tmpl=ro['question_index'],u=u_,gu=g[u_],gp=max(g[pl]),gpmin=min(g[pl]),pX=pl[int(np.argmax(g[pl]))],
                     lab=ro['label'],tl=ro['target_loc'],pol=ro['question_polarity']))
G7=pd.DataFrame(rows)
t_=G7.groupby(['tmpl','cond']).agg(n=('gu','size'),unk_b=('gu',lambda x:(x>1).mean()),per_b=('gp',lambda x:(x>1).mean()),gu=('gu','median'),gp=('gp','median')).round(2)
print(t_.unstack().to_string())
print('overall',G7.groupby('cond').agg(unk_b=('gu',lambda x:(x>1).mean()),per_b=('gp',lambda x:(x>1).mean()),both=('gpmin',lambda x:(x>1).mean())).round(3))
```