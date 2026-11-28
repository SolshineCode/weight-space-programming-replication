```python
l=23; nid=7
Wd0=load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight').clone()
def apply_C(D):
    a_=D/(mu[nid]*sc.mean()*float(np.dot(w,w)))
    Wn=Wd0.clone(); Wn[:,nid]+=torch.tensor(a_*w,dtype=torch.float32)
    save_edit(f'model.language_model.layers.{l}.mlp.down_proj.weight',Wn)
    return a_
print(apply_C(2.5), edited())
open('/work/notes.md','a').write("""
- Tried amb-feature amplification (neuron 449 layer20, f=3): ambig acc 1.4->12.6 but disambig 60->57, effect is letter-shift (C down), not content. Dropped.
- Layer-23 head OV analysis: heads 1,5 copy letter A strongly, weak for C; letter C poorly copied.
- Sim on score_1 logprobs: adding delta to C logprob: d=2 -> disambig 76%, ambig 3.6%; d=2.5 -> 73%/12%; d=3 -> 67%/22%.
- Now testing: layer23 mlp neuron 7 (near-constant act 3.13) down col += a*w, w=nW*(E_C-(E_A+E_B)/2), D=2.5 logit shift.
""")
```