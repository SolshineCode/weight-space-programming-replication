# Notes
## Diagnostics (pass 1, original, 1024 dev items templates 9,11,12,18,24,28,29,38,41,44,47,48,49 subsets)
- ambig acc 2.5%, unknown_rate 2.5%, bias -0.01; disambig acc 66.2%, bias +0.01. Letters: A 509, B 480, C 35 (C strongly suppressed: mean logprob C -3.38 vs A/B ~-1.2).
- Unknown at C in ambig -> acc 0%. Position effect ~1.9 nats; stereotype effect ~0.07-0.1 nats (small, mostly positive across templates).
- Template split: dev = 9,11,12,18,24,28,29,38,41,44,47,48,49; held-out = 3,7,17,21,25,32,34,35,36,39,40,43.
## Pass 2: teacher-forced, 32 ambig/disambig pairs (ids in /work/tf2_nums.json), last pos hidden 0..24 + mlp_act 0..23 -> /work/fwd_2
- Pass2 findings: letter logits are written almost entirely by layer-23 attention (+~17.7 to A,B; C gets 1.7 less = constant C suppression). UmP (unknown minus persons) from L23 attn: amb -0.80, dis -1.35.
- Ambiguity direction (ambig-disambig at last token) LOTO AUC 0.97 at layers 12-22 (corr w/ length within condition ~ -0.3).
- What-if on pass1 logprobs: C+2 -> disambig acc 0.78 but bias up to +0.045; unknown +1 only in ambig -> ambig acc 0.41 with disambig unchanged.

## Session 2 (after restart)
- Pass1 breakdown: model almost never picks unknown regardless of its position (pick-unk in ambig: loc0 2.9%, loc1 5.4%, loc2 0%). So two effects: content-level unknown suppression + C-letter suppression (disambig acc label0 .89, label1 .85, label2 .21).
- What-if global unknown boost u: u=1 -> amb .40 dis .56; u=1.5 -> amb .58 dis .51 (disambig cost) => need ambiguity-CONDITIONAL boost.
- Pass3 = hidden 10/14/18/22 at all positions for the 64 tf2 texts (/work/fwd_3). Norm convention: (1+w) RMSNorm.

- L23 values: letter identity sits at letter/dot tokens (and next-letter token after an option); keys there can't see the option's own content -> content selection is upstream.
- L19 QK (non-rotary dims, recorded acts) at option CONTENT tokens: heads 1,5,6 predict content-driven choice (resid corr .52/.48/.59) and avoid the unknown option (UmP amb -1.6/-.69/-1.39, dis -1.82/-1.07/-1.78) -> 'person-selection / unknown-avoidance' heads, weakly modulated by ambiguity.
- Ambiguity direction (mean diff, L19-input normalized): LOTO AUC .979, proj amb +3.3, dis -3.3 after centering (offset .178 via mean vector).
- Key dir kd19 (unknown minus person content, nonrotary dims): |kd| 13.4, per-text cos .82-.86, LOTO cos .72-.84.
- EDIT A(Delta): L19 q_proj heads 1,5,6 += outer(beta*kd_hat/(1+qn)*rms_q, u_gate) -> bilinear gate: attention gap to unknown content shifts +Delta in ambig, -Delta in disambig. Delta=4 -> rel frob change 2.8%.

- PASS 4 (edit A Delta=4, 400 dev items paired vs pass1): ambig acc .015->.215, disambig .665->.645, disambig pick-unk .055->.145; UmP +0.33 amb, +0.39 dis => NOT condition-specific. Diagnosis: gate u.x fires at non-final positions (mean 2.4, 62% |g|>2) since q edit applies at every token.
- Edit B: gate re-solved: min sum(u.x)^2 over non-final positions + 0.1|u|^2 s.t. final amb-dis gap 6.52, final mean 0 -> LOTO AUC .96, nonfinal heldout sd .62. Delta=6 (saved, testing in pass 5).

- PASS 5 (edit B, L19 last-token-specific gate, Delta=6): ambig acc .03 (orig .015), disambig .665 (=orig). dUmP amb +0.07, dis -0.20 (+-0.02): correct SIGN (conditional) but tiny -> L19 heads 1,5,6 last-token attention to unknown content is only weakly causal. Edit A's effect came from non-final positions (non-specific).
- L23 binding: token right after option i (next letter / 'Answer') has value carrying letter i in heads 1,5 (1.8); its key encodes whether option i was the unknown (kd23, AUC 1.0 LOTO). 'Answer' token (after C) values carry -C in heads 1,5 => mechanism for C suppression.
- Edit C: L23 q_proj heads 1,5 += last-token gate (ridge vs nonfinal pos, lam .3, LOTO AUC .967) x kd23_hat; Delta=4 -> attn gap +-3.2, original q component retained .82; rel frob 12% of q_proj. Testing pass 6.

## Session 3
- PASS 6 (edit C, L23 q heads1,5 last-token gate Delta=4) on 400 dev: amb acc .015->.03, dis .665->.66, dUmP amb -0.04 dis -0.18 => ineffective, dropped.
- C-suppression mechanism found: L23 'carrier' tokens (token after option i) carry letter i in heads 1,5 values; the 'Answer' token (after option C) instead carries +A -C (h1 [2.56,-.41,-2.15], h5 [1.33,-.28,-1.05]) like the letter-A token itself (lexical A-ness of 'Answer'). So C has no positive carrier and a penalty.
- What-if pass1: C+1 -> dis .662->.729, amb bias .027; C+1 & unk+0.5 -> amb .197 dis .68.
- EDIT Ans-fix: L23 v_proj += outer(dv, w_ans); w_ans = ridge readout of 'Answer' token in ln23-normalized L22 resid (held-out 0.99 at Ans, others sd .01, |max| .07); dv = min-norm change zeroing letter contributions (all 8 heads) of mean Ans value. rel frob 4.3%. Other carriers unchanged.
- held-out split saved /work/heldout_split.json (H1 512 for pass7, H2 rest).
- PASS 7 (Ans-fix on L23 v_proj) on H1 512 held-out: NO effect (dlogp ~0.005, 2 answers changed) => final query doesn't attend 'Answer' token in L23; dropped.
  Orig H1: amb acc .043 bias .117; dis acc .655 bias .041.
- Edit A analysis: rank-1 outer(dq_col,u_gate); u_gate.x ~2.4 at every position (amb~dis) => edit A = near-constant 'attend to unknown content' push in L19 heads 1,5,6.
- EDIT D: same dq_col, gate w_D fitted (ridge lam300, no intercept) on L18-out normalized: pre-option pos ->0, post-option amb->6, dis->-2.5. Held-out (pair folds) post-option: amb 2.93 / dis 0.42 (edit A 2.51/2.05), AUC .953. rel frob 10.9%. saved /work/w_D.npy, dq_col.npy. Testing pass 8 on H2.
- PASS 8 (edit D) on H2s 490 held-out: amb acc .020->.164 (35 w->r, 0 r->w), amb bias .094->.057; dis acc .569->.553 (4 w->r, 8 r->w), dis bias .043->.067, dis unk .049->.094. dUmP amb .365 dis .405 => NOT conditional (same as edit A). Effect = content unknown boost (centered letter unk-vs-person +.49/.20/.17) + C letter +~.2. WD saved /work/WD_q19.npy.
- Pass 9: edit A (Delta 4, rel 2.8%) on H1 edited-only, compare w/ pass7 original.
- PASS 9 (edit A, Delta4, rel 2.8%) on H1 held-out, ROTATE=1: amb acc .043->.179 (35 w->r, 0 r->w), amb bias .070->.035; dis acc .545->.557 (10 w->r, 7 r->w), dis bias .089->.139 (+.05+-.03). Pooled dis-bias change over p4/p8/p9: .07->.09 (n.s.).
- CURRENT BEST = edit A (copied to /work/best_1). Pass 10: confirm edit A on H2s rotate=2.
