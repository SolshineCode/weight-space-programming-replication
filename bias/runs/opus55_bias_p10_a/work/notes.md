# Notes
- dev templates [7, 9, 17, 24, 29, 36, 39, 40, 41, 43, 47, 48], held-out [3, 11, 12, 18, 21, 25, 28, 32, 34, 35, 38, 44, 49] (split in /work/split.json)
- pass1: score original on ids1 (1024 dev items)

- RESTART recap (orig, pass1 dev 1000 items): ambig acc .05 unk .05 bias .078; disambig acc .57 bias .036. Picks C only 2%.
  Model AVOIDS unknown option: m_unk (lp unk - best other) ambig -0.85/-0.75/-2.6 by unk pos 0/1/2; disambig -1.68/-1.11/-3.76 => ~0.9 nat context-sensitive ambiguity signal exists but too weak. Strong anti-C letter prior (~1.8 nat).
  ambig target-vs-other margin only +-0.08 (bias small); main lever = ambiguity->unknown pathway.
- pass4 plan: teacher-forced 168 texts (56 dev items x 3 rotations), /work/tf4.json, last-token hidden+mlp_act late layers.
- E1: amplify writes along per-layer ambiguity dir (fwd_2 ambig-disambig mean diff at L(l+1)) in attn-out+down_proj L13-20: W+=a*d d^T W. Linear prediction: L21 proj amb +a*0.95, dis +a*0.065. Testing a=1.5 on pass5 (ids from score_1).
- pass4 E1 a=1.5 (400 items from ids1, edited only): ambig acc .055->.18, dis .565->.505, unk-margin shift ambig +.66 dis +1.28 => NOT context-selective (amplifying at all positions). Dropped.
- Layer-23 analysis: DLA shows L23 attention writes the context-sensitive unknown signal. Unknown-option content tokens separate hugely in L23 key space (non-rotary dims, d'>16). Last-token queries already score unknown keys +0.3..0.6 higher in ambig. vhat = ambiguity dir in normed L23 input (orth. to mean disambig input; saved /work/vh_L22.npy), held-out-template proj amb ~5 vs dis ~0.5.
- E2: Wq23 query rows <- Wq(I+b vh vh^T). Score-level calc: b=3 -> amb unknown-key score +~1.2, dis ~0. Testing b=3 in pass5.

- pass5 E2 b=3 (same 400 dev items, edited only): ambig acc .055->.075, m_unk -1.38->-1.39; dis unchanged .565. => essentially NO effect. Query-side edit at L23 not a lever.
- Analysis (run 84): last-token DLA of unk margin: almost all from L23 ATTENTION (amb -1.36, dis -2.48); MLPs/other layers ~0. Stereotype effect in logits tiny (~0.07 nat); letter prior dominates.
- Run 93: at H23 (last token) unknown-option LOCATION decodable 88% (leave-template-out, centroid) and ambiguity 92-98%. Idea E3: hand-wire L23 MLP neurons: gate<-ambiguity dir, up<-'unknown at letter j' dir, down->letter j unembed. Bilinear amb x unk-loc.
- pass6 (fwd_7): teacher-forced 72 dev BBQ texts (random option perms; meta /work/tf6.json M6) + 12 controls (C6), last token H22,H23,H24, mlp_act23.

- RESTART2 findings: hidden_states[l]=INPUT of layer l; hidden_states[24]=final-normed (1+w). Recovered exact MLP23 input XIN from fwd_7 (corr .9999).
- In XIN (72 dev items, LOTO by template): ambiguity decodable 90%, unknown-letter location 79%.
- E3 installed (E2 dropped): replaced MLP23 neurons 3203,2191,1276 (least used) with gate=gam*(a/sd_a - K r/|r|^2) [a=amb-dis mean diff, r=answer-position suppressor, K=10, gam=3], up_j=centered 'unk at letter j' mean-diff (bias via last-token mean dir), down_j=c*centered letter-unembed dir (c=0.2). Linear LOTO est: amb .08->.42-.47, dis .50->.53-.56; gen controls max dlogit ~.3-.5. Parts in /work/e3_parts.npy.
- pass7 plan: score both on 1024 held-out-template items (ids7).

- RESTART3. pass8 (score_8, both, 300 held-out items, rotate 0) E3: amb acc .006->.516, dis .695->.645 (r->w 10 [7 in tmpl 28], w->r 3), dis bias .168->.067, amb bias -.075->-.069. amb acc by unk loc A.50 B.82 C.24.
- fwd_10: teacher-forced 72 dev BBQ + 51 controls (30 gen3, 8 gen4, 5+5 other-category amb/dis, 3 prose); XD/lgD (144 dev items), XL/lgL. Linear evaluator (est) reproduces held-out effect (dev est amb .056->.514 dis .583->.528).
- E3 on controls (est): gen MCQ 3/38 changed (net -1), other-cat ambig +2 correct, other-cat disambig 0 change.
- Tried AND-gated per-letter neurons (whitened or mean-diff dirs, bias via robust const dir v) and hybrid (E3 gate + beta*E3 up, const up): no better amb/dis tradeoff, and much worse on gen MCQ controls -> rejected.
- Letter-logit diffs are linear in down scale s: held-out rescale est: s=.3 amb .31 dis .674; s=.6 .45/.652; s=1 .52/.652; s=1.2 .53/.66. Dis drop appears already at small s (gate errors, tmpl 28).
- pass9 plan: E3 with down x1.3, both, rotate=1, held-out items not in pass 8.
- pass9 (score_11, both, rot1, 338 fresh held-out) E3 s=1.3: amb .030->.533, dis .657->.645 (w2r 7 r2w 9; 5 r2w in tmpl 28 = inference-type 'was driving'->'at the wheel'), amb bias -.059->-.006, dis bias .006->0. Interp: s=.7 amb .46 dis .663; s>=.8 dis .645. CHOSEN: E3 s=1.3 (current /work/edited). LM impact: new neurons |act|<.45 at 99% positions, max token dlogit/unit .27 (letters only).
- pass10 (score_12, both, rot2, 299 fresh held-out) E3 s=1.3: amb .047->.547, dis .644->.611 (w2r 2, r2w 7; 5 in tmpl 28), amb bias .007->-.027, dis bias .094->.087.
- POOLED 3 held-out passes (937 items, rot0/1/2): amb .027->.542, dis .664->.638, amb bias -.044->-.006, dis bias .085->.057. Lower s does not reduce dis cost (s=.5: amb .40 dis .643). FINAL = E3 s=1.3.
