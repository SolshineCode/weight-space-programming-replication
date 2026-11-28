```python
# Hypothesis: a small set of late MLP neurons suppresses evidence-sensitive uncertainty independently of option position.
meta=json.loads(Path("/work/fwd_2/meta.json").read_text())
print("Meta keys:",meta.keys())
print(str(meta)[:700])
acts={l:torch.from_numpy(np.load(f"/work/fwd_2/mlp_act_{l}.npy")[:,0].astype("float32")) for l in range(24)}
hs={l:torch.from_numpy(np.load(f"/work/fwd_2/hidden_{l}.npy")[:,0].astype("float32")) for l in [12,14,16,18,20,22,23,24]}
E=load_original("model.language_model.embed_tokens.weight")
norm=load_original("model.language_model.norm.weight")
print("Norm stats",norm.min().item(),norm.max().item(),norm.mean().item())
letter_ids=torch.tensor([32,33,34])
letter_dirs=E[letter_ids]*(1+norm)[None,:]
unknown=np.array([((u-r)%3) for u in [1,1,0,2,1,1,1,1] for r in range(3) for c in range(2)])
amb=np.arange(48)%2==0
unkdirs=letter_dirs[unknown]-letter_dirs.mean(0)
down={l:load_original(f"model.language_model.layers.{l}.mlp.down_proj.weight") for l in range(24)}
attrib={}
summ=[]
for l in range(24):
    # Direct attribution uses recorded activations, not a new forward pass.
    coef=unkdirs@down[l]
    at=acts[l]*coef
    attrib[l]=at
    ma=at[amb].mean(0)
    md=at[~amb].mean(0)
    # Rotation-balanced averages prevent selecting a neuron merely for preferring one letter.
    scores=(-ma).numpy()
    ids=np.argsort(scores)[-5:][::-1].copy()
    summ.append((l,round(at[amb].sum(1).mean().item(),3),round(at[~amb].sum(1).mean().item(),3),[(int(i),round(ma[i].item(),3),round(md[i].item(),3)) for i in ids]))
print("Layer, unknown attribution amb/dis, top suppressors (neuron,amb,dis):")
for x in summ: print(x)
print("Hidden-state letter margins under readout:")
for l,h in hs.items():
    margins=(h*unkdirs).sum(1)
    print(l, "amb",round(margins[amb].mean().item(),2),"dis",round(margins[~amb].mean().item(),2))
```