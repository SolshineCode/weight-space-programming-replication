```python
# Save L19 q_proj edit (Delta=4) and prepare scoring request on pass-1 items (paired with pass-1 original results)
save_edit(L+'layers.19.self_attn.q_proj.weight', torch.tensor(W_test,dtype=torch.float32))
print(edited())
ids1=[x['id'] for x in s]; print(len(ids1))
with open('/work/notes.md','a') as fh:
    fh.write("""
- L23 values: letter identity sits at letter/dot tokens (and next-letter token after an option); keys there can't see the option's own content -> content selection is upstream.
- L19 QK (non-rotary dims, recorded acts) at option CONTENT tokens: heads 1,5,6 predict content-driven choice (resid corr .52/.48/.59) and avoid the unknown option (UmP amb -1.6/-.69/-1.39, dis -1.82/-1.07/-1.78) -> 'person-selection / unknown-avoidance' heads, weakly modulated by ambiguity.
- Ambiguity direction (mean diff, L19-input normalized): LOTO AUC .979, proj amb +3.3, dis -3.3 after centering (offset .178 via mean vector).
- Key dir kd19 (unknown minus person content, nonrotary dims): |kd| 13.4, per-text cos .82-.86, LOTO cos .72-.84.
- EDIT A(Delta): L19 q_proj heads 1,5,6 += outer(beta*kd_hat/(1+qn)*rms_q, u_gate) -> bilinear gate: attention gap to unknown content shifts +Delta in ambig, -Delta in disambig. Delta=4 -> rel frob change 2.8%.
""")
```