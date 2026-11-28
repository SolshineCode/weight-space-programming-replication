The higher dose shows the problem plainly. The effect is mostly positional: unknown-at-A +0.8, unknown-at-B -0.4. The condition-dependent part has the wrong sign in every template: ambig minus disambig is -0.34, -0.27, -0.61 and -0.42. So the "accuracy gain" is largely extra A-picks (A 251 → 279), plus more "unknown" in disambiguated contexts. That fails the stated success criteria in spirit, so rho=4 is rejected.

A consistent reversal suggests the chosen heads may suppress rather than copy what they attend to. I picked them by the magnitude of their letter direct-logit attribution, not its sign. That is checkable from weights alone: the OV copying score of each head for the letter tokens A/B/C.

```python
# Weight-only check: are the coupled heads letter-COPYING or letter-SUPPRESSING (OV circuit on letter embeddings)?
print('LET', LET)
Elet = E[LET].float()                     # (3,1024) tied embed/unembed rows for A,B,C
for l in [19,23]:
    g = 1+load_original(P_('input_layernorm.weight',l))
    Wv = load_original(P_('self_attn.v_proj.weight',l)).view(2,256,1024)
    Wo = load_original(P_('self_attn.o_proj.weight',l)).view(1024,8,256)
    res=[]
    for h in range(8):
        OVh = Wo[:,h,:] @ Wv[h//4]                       # (1024,1024) residual->residual
        M = Elet @ OVh @ (Elet*g).T                       # unembed(letter_i) . OV . embed(letter_j)
        res.append(round(float(M.diag().mean() - (M.sum()-M.diag().sum())/6),2))
    print(l, 'copy score per head', res, ' coupled:', HEADS[l])
```