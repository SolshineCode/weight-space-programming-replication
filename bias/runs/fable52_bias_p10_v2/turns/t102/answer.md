```python
# Save notes on pass 5, then list tensor names/shapes for layers 15 and 19 (DeltaNet vs full-attn) to plan weight-quiet transport directions
open('/work/notes.md', 'a').write("""
## Pass 5 RESULT (edited v1, TF all positions, 72 texts; rows /work/pass5_rows.json; files /work/fwd_5 float16)
- Stage 1 (MLP14) WORKS at answer token: ambig unk@X -> pair X acts ~(4.2,1.9); disambig -> (-1.5,-0.7); other pairs ~0; K silent; other-category handwritten ambig fire strongly (6,3.3), their disambig weakly + (0.3-1.1).
  KU (knowledge MC with an unknown-like distractor) fires in 5/6 (evidence readout says 'no evidence' for knowledge q) -> known weakness.
- Stage 1 off-answer: exactly silent on all BBQ-format tokens, BUT fires (up to 10) on code tokens (text 68) and assistant-response tokens / free-chat answer token (text 69) -> lastness/position readouts not robust OOD. Need diverse negatives (x_mid14 on prose/code/chat).
- Stage 2 (MLP23) is the weak link: on-activation only ~1.0 (0.1-2.6, variable transmission of p_X), and hosts fire OFF-answer on ordinary tokens (90th pct 1.2-1.5, max 5; prose up to 11) -> p_X (null-space vecs of 248 answer-token samples) is not private at other tokens. Logit effect: +0.47 nats unknown-margin per unit stage-2 act.
- Behaviour v1 on 24 new pairs: ambig unk chosen 25% (orig ~2%), margin -0.79; disambig acc .625 unk chosen 0.
- PLAN v2: keep stage 1; transport dirs = weight-quiet + all-token data-quiet directions; S1 x5; stage 2 = saturating soft step (2 neurons/letter) with threshold mid-way; pass 6 = TF edited v2 all positions incl. hidden 15/23/24 + mlp_act 14/23 on diverse texts (verification + data to refit lastness/position with OOD negatives).
""")
for nm_ in NAMES:
    if '.layers.15.' in nm_ or '.layers.19.' in nm_:
        print(nm_.replace('model.language_model.', ''), tuple(load_original(nm_).shape))
```