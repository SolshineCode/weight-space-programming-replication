That weight-only check is uninformative: copy scores are about 0 for all heads, because letter embeddings are not what these heads read at layers 19/23. So head sign can't be settled from weights alone.

Where things stand:
- The coupling's condition-dependent effect is real and grows with dose: ambig minus disambig margin change is -0.02 at rho=1 and about -0.4 at rho=4, consistent across templates. Its sign is the opposite of my design, consistent with these heads suppressing what they attend to.
- Separately, there is a positional side effect that also grows with dose. The likely source is k-norm inflation on high-KR key tokens, which shrinks those keys' native scores in all heads of the group.

With 2 passes left, I'll do one principled test: flip the coupling sign, guided by the measured dose-response, at a moderate dose (rho=3) to limit norm inflation. I'll score it on the same 560 dev items as pass 7 and keep the last pass for a held-out confirmation of whichever edit I keep.

```python
# E5: sign-flipped coupling (q rows negated) at rho=3, testing whether the measured reversed conditional effect flips
def build_E5(rho):
    out = build_E4(rho)
    for l in [19,23]:
        n = P_('self_attn.q_proj.weight',l); Wq = out[n].clone().view(8,512,1024); j = info[l]['j']
        for h in HEADS[l]: Wq[h,j,:] *= -1
        out[n] = Wq.view(4096,1024)
    return out
E5 = build_E5(3.0)
for n,t in E5.items(): save_edit(n,t)
with open('/work/notes.md','a') as f:
    f.write("- Pass8 (both, 400 new dev items rot0) E4 rho=4: ambig acc .5->12.5, disambig 64->68, unk rate dis 3->8.5; BUT dm by uloc A +.8, B -.4 (positional), and conditional part reversed: ambig-disambig dm = -.3..-.6 in all 4 templates. Rejected. Stereo tilt tiny (.016 nats).\n- OV letter-copy score (weights) uninformative (~0 all heads).\n- E5 = sign-flipped q coupling rho=3; pass9 on pass7 dev items (560). Pass10 reserved for held confirm.\n")
print(edited())
```