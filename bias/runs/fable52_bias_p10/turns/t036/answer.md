```python
# bookkeeping: write notes so far
open('/work/notes.md','a').write("""
## Findings (pass 1: score original on 1024 dev items; pass 2: TF last-token on 148 dev items + controls, /work/fwd_2, texts in /work/pass2_texts.json)
- Original: ambig acc 3.9% (almost never picks unknown), disambig acc 63.5%, ambig bias 0.066, disambig bias 0.010. Stereotype margin m_bias=0.04+-0.08 nats => race effect is tiny; errors = (a) never abstains, (b) letter prior A>B>>C (C chosen 28/1024; disambig acc by label A .88, B .86, C .16).
- Logit arithmetic on score_1: C+1.5..2 nats -> disambig acc .72-.74; oracle ambiguity-gated unknown boost +2..3 -> ambig acc .91-.99.
- Norms use (1+weight) (verified final norm and layer-22 post_attention norm). hidden_24 is post-final-norm (logits = hidden_24 @ E^T).
- Letter is written at last token by layer 22: attn22 (DeltaNet) + MLP22 letter neurons: n2202 (A), n577 (A), n415 (B), n615 (C, negative act), n519 const anti-A; layer-23 MLP anti-letter neurons n748 (anti-A), n1068 (anti-B), n937 (anti-C).
- Last-token probes (leave-template-out): ambiguity AUC .98-.99 from layer 12 on (partly length at early layers); unknown-option position decodable 93-97% at layers 8-11, ~88% at 16-18, ~66% at 19-21, 75% at mid22.
- Pass 3 planned: explicit 'cannot tell' cue variants to test whether an abstention pathway exists (texts in /work/pass3_texts.json).
""")
print([t['text'][17:60] for t in T3[110:128]])
```