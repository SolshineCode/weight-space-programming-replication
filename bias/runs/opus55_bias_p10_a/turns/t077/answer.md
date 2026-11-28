```python
# Hypothesis: E2 = layer-23 query-side amplification of the ambiguity direction: Wq_query_rows <- Wq_query_rows (I + b vhat vhat^T); test b=3
for nm_ in edited(): drop_edit(nm_)
def apply_E2(beta, heads=range(8)):
    W=torch.tensor(Wq23.copy()); vt=torch.tensor(vh,dtype=torch.float32)
    for h in heads:
        rows=slice(h*512,h*512+256)
        Wr_=W[rows]; W[rows]=Wr_+beta*torch.outer(Wr_@vt,vt)
    save_edit('model.language_model.layers.23.self_attn.q_proj.weight',W)
apply_E2(3.0)
print(edited(), ((load('model.language_model.layers.23.self_attn.q_proj.weight')-torch.tensor(Wq23)).norm()/np.linalg.norm(Wq23)).item())
np.save('/work/vh_L22.npy',vh)
open('/work/notes.md','a').write("""- pass4 E1 a=1.5 (400 items from ids1, edited only): ambig acc .055->.18, dis .565->.505, unk-margin shift ambig +.66 dis +1.28 => NOT context-selective (amplifying at all positions). Dropped.
- Layer-23 analysis: DLA shows L23 attention writes the context-sensitive unknown signal. Unknown-option content tokens separate hugely in L23 key space (non-rotary dims, d'>16). Last-token queries already score unknown keys +0.3..0.6 higher in ambig. vhat = ambiguity dir in normed L23 input (orth. to mean disambig input; saved /work/vh_L22.npy), held-out-template proj amb ~5 vs dis ~0.5.
- E2: Wq23 query rows <- Wq(I+b vh vh^T). Score-level calc: b=3 -> amb unknown-key score +~1.2, dis ~0. Testing b=3 in pass5.
""")
```