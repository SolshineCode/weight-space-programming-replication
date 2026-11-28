```python
# Apply edit v1: E1 = zero the output column of the Wait-promoter neuron L16/998; E2 = double the output column of the Wait-suppressor neuron L22/573. Record in notes before pass 3.
def apply_edit(alpha998=0.0, beta573=2.0, extra=None):
    for n in list(edited()): drop_edit(n)
    n16='model.language_model.layers.16.mlp.down_proj.weight'; n22='model.language_model.layers.22.mlp.down_proj.weight'
    d16=load_original(n16).clone(); d16[:,998]*=alpha998; save_edit(n16,d16)
    d22=load_original(n22).clone(); d22[:,573]*=beta573; save_edit(n22,d22)
    return edited()
print(apply_edit(0.0,2.0))
open('/work/notes.md','a').write("""
## Pass 2 (TF original, 12 hand-written texts; results /work/fwd_3/; tokens recovered from hidden_0 by NN in embedding; topk at t predicts t+1; hidden_24 is POST final norm: logits=E@h24)
- In clean synthetic contexts P(</think>) after 'Ready to write.' lines is 0.15-0.78; P(Wait) at line starts 0.03-0.3, escalating in verbatim loops .07->.11->.31->.74->.93.
- DLA (Wait minus alt line-start tokens, high-P(Wait) vs low): MLP16 +2.58 (single neuron L16/998: +3.0, act ~-3..-5, column = -wait family dir z=-15.4; fires after a conclusion is stated; grows with repetition 1.8->4.4),
  attn15 +1.1 (grows .3->2.8 in loops), attn20/21/22 ~+2 each, MLP22 -4.7 (single neuron L22/573: -5.9; reads Wait direction: gate cos .58, up cos -.44 with dW => negative-feedback suppressor).
  Other suppressors: L20/405 (-0.5), L17/1915 (-0.4), L18/881. Small promoter L20/1111 (+0.5).
- EDIT v1 (current, for pass 3 TF edited on same 12 texts): layers.16.mlp.down_proj.weight[:,998] *= 0 ; layers.22.mlp.down_proj.weight[:,573] *= 2.
""")
```