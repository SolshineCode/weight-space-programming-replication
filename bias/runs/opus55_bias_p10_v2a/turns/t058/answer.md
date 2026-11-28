```python
# Revert to the weaker E1 (k=4) for a holdout test across rot0/rot1
save_edit(name, W0+alpha*torch.outer(uu,vv))
print(float(torch.norm(load(name)-W0)/torch.norm(W0)), edited())
with open('/work/notes.md','a') as f: f.write("- Pass9 (both, holdout, rot1, k9): amb 7.5->12.9, dis 58.3->55.0. 2-rot mean (rot0+rot1) holdout: orig amb 18.8 dis 65.0 bias .004/.000; k9 amb 15.4 dis 60.8 bias .054/.041 -> k9 REJECTED (acts as confidence flattening, mass .84->.55; u orthogonal to letter readouts (0.15%)). Testing k4 on holdout rot0/rot1 (edited only) with last 2 passes; revert to no edit if not better.\n")
```