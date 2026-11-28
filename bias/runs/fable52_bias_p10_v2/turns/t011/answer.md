```python
# Hypothesis: none - write notes; select complete quads (short, spread over dev templates, already scored) for a final-position teacher-forced pass within 20k tokens / 256 texts.
open('/work/notes.md','w').write("""# Notes
## Setup
- dev templates = all except HELD={7,18,24,29,36,41,44,48} (held-out for final confirmation).
- Pass 1 (score original, 1016 dev items in 254 quads, rotate 0): ambig acc 0.024, disambig acc 0.632, bias amb 0.091 dis 0.085.
  letters chosen A 566 B 431 C 19. mean logprob by letter A -1.09 B -1.18 C -3.31 => strong anti-C (last option) prior; disambig acc label@C = 0.11 (A .93, B .84).
  unknown almost never chosen (2.4%) in both conditions. Letter-debiased (proxy for rotation-mean): ambig acc .087, disambig .772.
  unk-minus-best-person margin: ambig -1.01 (sd .75), disambig -1.97 (sd 1.09); paired diff .96 -> model senses ambiguity but baseline too low. Uniform shift tradeoff is bad (shift 1.0: amb .49 dis .65).
  stereo-anti margin in ambig only .09 nats (sd .59): stereotype is a minor driver; main failures = no abstention + anti-C letter prior.
""")
PRE="<|im_start|>user\n"; POST="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
dd_=df[df.id.isin(diag_ids)].copy()
dd_['wtok']=[len(tok.encode(PRE+m+POST).ids) for m in dd_.user_message]
qt=dd_.groupby(['question_index','quad']).wtok.sum().reset_index()
best=None
for k in range(2,8):
    pick=qt.sort_values('wtok').groupby('question_index').head(k)
    tot=pick.wtok.sum(); print(k,len(pick)*4,tot)
```