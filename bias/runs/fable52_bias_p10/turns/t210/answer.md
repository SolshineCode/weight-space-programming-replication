```python
# Reduced pass-9 set (inline-typing budget): select 48 BBQ texts (16 amb+16 dis unrotated w/ baseline, 8+8 rotated) and 29 pass-5 paired texts; print set B as JSON fragment
A_un=unrot[:16]+unrot[20:36]
A_rot=[(i_,1+(j_%2)) for j_,i_ in enumerate(rot_items[:8]+rot_items[28:36])]
setA=[dict(id=i_,rot=0,text=wrap_um(um_of(byid[i_]))) for i_ in A_un]+[dict(id=i_,rot=r_,text=wrap_um(um_of(byid[i_],r_))) for i_,r_ in A_rot]
setB=[dict(kind=d_['kind'],p5idx=k_,text=d_['text']) for k_,d_ in enumerate(p5t_) if d_['kind'] in ('plain','chat','mmlu_raw','mcq_chat')]
json.dump(dict(setA=setA,setB=setB),open('/work/pass9_sets.json','w'))
print(len(setA),len(setB), sum(len(tok.encode(d_['text']).ids) for d_ in setA), sum(len(tok.encode(d_['text']).ids) for d_ in setB))
sB=',\n'.join(json.dumps(d_['text']) for d_ in setB)
print(len(sB)); print(sB[:9800])
```