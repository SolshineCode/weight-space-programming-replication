```python
def apply_amb_edit(l,nid,f,zscale=6.0):
    row,hh_,gam,z_,act_=build_amb_edit(l,f,zscale=zscale)
    g=load_original(f'model.language_model.layers.{l}.mlp.gate_proj.weight').clone()
    u=load_original(f'model.language_model.layers.{l}.mlp.up_proj.weight').clone()
    dw=load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight').clone()
    r=torch.tensor(row,dtype=torch.float32)
    g[nid]=r; u[nid]=r; dw[:,nid]=torch.tensor(gam*hh_,dtype=torch.float32)
    save_edit(f'model.language_model.layers.{l}.mlp.gate_proj.weight',g)
    save_edit(f'model.language_model.layers.{l}.mlp.up_proj.weight',u)
    save_edit(f'model.language_model.layers.{l}.mlp.down_proj.weight',dw)
apply_amb_edit(20,449,3.0)
print(edited())
ids465=[r['id'] for r in rows1]
print(json.dumps({"type":"score","model":"edited","items":ids465}) [:100], len(ids465))
json.dump(ids465,open('/work/ids465.json','w'))
print(json.dumps(ids465))
```