```python
# Hypothesis: amplifying the ambiguity direction (ambig-minus-disambig residual mean diff) in what layers 13-18 write will raise unknown answers in ambiguous contexts more than in disambiguated ones
import torch
def writers(l):
    pre=f'model.language_model.layers.{l}.'
    att=pre+('self_attn.o_proj.weight' if l in (3,7,11,15,19,23) else 'linear_attn.out_proj.weight')
    return [att, pre+'mlp.down_proj.weight']
def amplify(layers,beta,dirs):
    for l in layers:
        u=torch.tensor(dirs[l],dtype=torch.float32)
        for n in writers(l):
            W=load_original(n)
            save_edit(n, W+beta*torch.outer(u,u@W))
for n in edited(): drop_edit(n)
amplify(range(13,19),3.0,dn)
print(edited())
open('/work/notes.md','w').write("""# Notes
- Splits: dev = templates 7,17,28,32,35,39 (ids 480-559,1080-1159,2280-2479,3080-3279,3680-3879,4480-4679); held = 40,41,43,44,47 (4680-5079,5280-5679,6080-6279); analysis (teacher-forced) = other templates.
- target_loc = stereotype-consistent answer for both polarities.
- Pass1 original dev rot0: ambig acc 2.9%, bias .042; disambig acc 63.5%; letters A542 B385 C33. Position-debiased approx: ambig acc 5.8% bias .06, disambig 75%.
- Main failure: model almost never picks 'unknown'. Stereotype tilt small.
- Pass2 TF (56 texts, 14 matched tuples, analysis templates): final-token residual has very consistent ambig-minus-disambig direction (paired diffs mean cos .63), straddles 0 in L14-18; dn[l]=normalized mean diff.
- E1: W += beta*u u^T W for attn-out and down_proj in L13-18, u=dn[l], beta=3. (testing pass3)
""")
```