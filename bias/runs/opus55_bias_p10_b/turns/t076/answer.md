```python
# Save edit C (Delta=4) and note
WC=build_q23(4.0); save_edit(L+'layers.23.self_attn.q_proj.weight', torch.tensor(WC,dtype=torch.float32)); np.save('/work/ug22.npy',ug22)
with open('/work/notes.md','a') as fh:
    fh.write("""
- PASS 5 (edit B, L19 last-token-specific gate, Delta=6): ambig acc .03 (orig .015), disambig .665 (=orig). dUmP amb +0.07, dis -0.20 (+-0.02): correct SIGN (conditional) but tiny -> L19 heads 1,5,6 last-token attention to unknown content is only weakly causal. Edit A's effect came from non-final positions (non-specific).
- L23 binding: token right after option i (next letter / 'Answer') has value carrying letter i in heads 1,5 (1.8); its key encodes whether option i was the unknown (kd23, AUC 1.0 LOTO). 'Answer' token (after C) values carry -C in heads 1,5 => mechanism for C suppression.
- Edit C: L23 q_proj heads 1,5 += last-token gate (ridge vs nonfinal pos, lam .3, LOTO AUC .967) x kd23_hat; Delta=4 -> attn gap +-3.2, original q component retained .82; rel frob 12% of q_proj. Testing pass 6.
""")
edited()
```