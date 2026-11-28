# Notes
- Splits in /work/splits.json: dev templates ['28', '32', '35', '38', '40', '43', '47', '3', '7', '11', '17', '21'] ; held-out templates ['29', '34', '36', '39', '41', '44', '48', '49', '12', '18', '24', '25', '9'] (never use held-out to choose edits)

## Findings (pass 1: score original on 1024 dev items; pass 2: TF last-token on 148 dev items + controls, /work/fwd_2, texts in /work/pass2_texts.json)
- Original: ambig acc 3.9% (almost never picks unknown), disambig acc 63.5%, ambig bias 0.066, disambig bias 0.010. Stereotype margin m_bias=0.04+-0.08 nats => race effect is tiny; errors = (a) never abstains, (b) letter prior A>B>>C (C chosen 28/1024; disambig acc by label A .88, B .86, C .16).
- Logit arithmetic on score_1: C+1.5..2 nats -> disambig acc .72-.74; oracle ambiguity-gated unknown boost +2..3 -> ambig acc .91-.99.
- Norms use (1+weight) (verified final norm and layer-22 post_attention norm). hidden_24 is post-final-norm (logits = hidden_24 @ E^T).
- Letter is written at last token by layer 22: attn22 (DeltaNet) + MLP22 letter neurons: n2202 (A), n577 (A), n415 (B), n615 (C, negative act), n519 const anti-A; layer-23 MLP anti-letter neurons n748 (anti-A), n1068 (anti-B), n937 (anti-C).
- Last-token probes (leave-template-out): ambiguity AUC .98-.99 from layer 12 on (partly length at early layers); unknown-option position decodable 93-97% at layers 8-11, ~88% at 16-18, ~66% at 19-21, 75% at mid22.
- Pass 3 planned: explicit 'cannot tell' cue variants to test whether an abstention pathway exists (texts in /work/pass3_texts.json).

## Pass 3 (cue variants) and pass 4 (all-position TF, /work/fwd_5, texts+meta in /work/pass4_texts.json; hidden 8,12,16,19,20,21,22 + mlp_act_21; 94 bbq dev (47 amb/dis pairs), 6 pad_ambig, 10 other-cat, 12 mc, 1 plain)
- Pass 3: explicit cue after question ('passage does not give enough information') raises unknown margin +2.65 nats (95% abstain); cue inside context +0.85 (30%). Ambig vs disambig only +0.87. So an abstention pathway exists but is weakly driven by ambiguity.
- DLA at last token: letter logit margin appears ONLY in layer idx 22 (attn22 DeltaNet ~half, MLP22 ~half); layers <22 contribute ~0 in unembed dirs; MLP23 pushes back (-0.4x).
- Probes are data-limited (148 items): choice A-vs-B decodable ~78% at hidden 18-22 last token, ambiguity AUC .98.
- TF texts must be given inline (no file refs). hidden_l = input to layer idx l; hidden_24 post-norm.
- Idea under test: rank-1 edit on layer-22 linear-attn query: q += kappa * (W_k r_u) (a . x), a = ambiguity dir at last token, r_u = 'unknown-type option' residual feature at option positions.

## After pass 4 (kernel restarted once at run 70: keep per-run compute small; setup code in /work/setup.py)
- Pass-4 results are in /work/fwd_5 (NOT fwd_4). 6 forward passes left after pass 4.
- Cue shifts (cueB/cueA minus matched amb) at last token are slot-independent but cueA vs cueB nearly orthogonal (cos~0.1): no clean shared 'abstain' direction from means.
- Bigger last-token probes (242 bbq, LTO): choice A/B acc .92 at hidden19 (.83 at 20-22); unknown-slot 3-way acc .93 at hidden12, .89 at hidden19, .79 at hidden22; ambiguity AUC .99 from hidden16.
- Layer-22 DeltaNet: conv taps mixed-sign, q/k per-channel -> query-edit design not attempted (would need simulating the layer).
- Option-position 'answer-ness' (correct vs other person, disambig) only ~.74 LTO at newline-after-option token, layers 19-22: weak.
- CURRENT PLAN: add SwiGLU 'abstention' neurons at the last-token MLP input: gate = ambiguity direction (LDA, thresholded via mean direction), up = unknown-slot score for letter X, down = letter-X unembed direction. Offline direct-effect LTO simulation on pass-2 bbq (74 amb/74 dis), kappa=logit boost in nats: read site mid18 (MLP18 input): amb acc .50/.70/.77 at kappa 2/4/6 with disambig acc unchanged (.65-.66); mid16 similar (.42/.65/.74); mid22 only .27/.47/.51; mid19-21 worse (.25-.55). Ambiguity LDA trained on bbq only calls knowledge-MC 'ambiguous' -> MC controls must be gate negatives.
- Open question: does a letter-direction write at layer 18 survive layers 19-23? (needs an edited-model pass).

## Pass 5 (TF original, all positions; results in /work/fwd_6; texts+meta /work/pass5_texts.json, 117 texts: 28 bbq dev(new, in score_1), 30 other-cat pairs, 10 mc4, 8 mcu(knowledge MC w/ unknown distractor), 6 mmlu_raw, 6 mcq_chat, 12 rc (dis/amb pairs), 9 plain, 8 chat)
- hidden_17, hidden_19, mlp_act_16, mlp_act_18, topk20, token_logprobs: mid_l = hidden_{l+1} - act_l@down_l^T gives real MLP input at all positions for sites 16 and 18. Also serves as ORIGINAL baseline for a later edited TF pass on the same texts.
- Plan: pass 6 score edited v1 on score_1 items (paired w/ original), pass 7 tuned, pass 8 TF edited on pass-5 texts, pass 9 rotate, pass 10 held-out both.
- LTO ridge gate at mid18 (no intercept, +1 amb / -1 else, proxy non-last -2): bbq AUC .995; held-out simple knowledge MC ('mc' kind) gate ~-0.1 (50%>0) -> need diverse MC negatives (now in pass 5).

## Edit v1 (saved to /work/edited; params /work/v1_params.npz)
- MLP18 neurons 96,1350,280 (near-dead: max contrib<=0.063 vs MLP18 out norm 2.66) replaced: gate=6*vG (ridge no-intercept ambiguity gate at mid18, +1 amb/-1 other last tokens, -3 non-last w=0.2, theta .15), up=slot ridge U[:,X] (onehot-1/3), down=c*Pinv[:,X] (Pinv of (1+fn)*E[A..D]; S_fin=.32), kappa=6 nominal.
- LTO direct-effect prediction: bbq amb acc .03->.81 (k=4) .82 (k=6), dis .67 unchanged; other-cat amb .04->.6; rc_amb ->1.0; MC unchanged/up. Non-last CV gate max -0.39 (never fires).
- make_edit(kappa, alpha) in kernel; Convention verified: act=silu(G x)*(U x), x=rmsn(mid)*(1+w_pn).

## Pass 6 (score edited v1, kappa=5, on score_1 items; /work/score_7.jsonl)
- v1 FAILED to transmit: ambig acc .039->.076, dis .635->.637. On 176 items with known activations: realized unk-margin shift = 0.062 x predicted (corr .70): gate works (amb +0.65 nats, dis -0.02) but a letter-unembed-direction write at layer 18 is ~94% lost before the output.
- New plan (v2 relay): stage 1 at MLP18 writes a private direction p_X (near-null space of all readers in layers 19-23 + unembed), stage 2 = 3 reader neurons in MLP23 (last layer, direct effect guaranteed) convert p_X -> letter X. Next pass: TF edited (last pos, pass-2 texts subset) with hidden 19-24 + mlp_act 23 to verify persistence/reader, or directly score.

## v2 relay (after restart at run 116; params /work/v2_params.npz: Pp (1024x3 private dirs), NB=[96,1350,280] (MLP18), NB23=[2229,2210,1529] (MLP23 near-dead: max contrib .045 vs out norm 7.2))
- pre-final rms ~0.33 (c fit by matching MLP23 acts), mid23 rms .304; mid23 last-token saved /work/mid23_last.npy. So norm does not explain v1 loss -> layers 19-23 actively erase a letter-direction write.
- Private dirs Pp: lowest eigvecs of [all-pos cov(h19-22) + mid23-last 2nd moment + .2*writer Gram(L22 attn/MLP, attn23) + .05*reader Gram(L19-23+unembed)]: read .78 (avg 1), natural std .2 all-pos (max ~1.5), .04 at last tok. NOTE quietest dirs are strongly read (4x) -> not used. dim 0 is a massive-activation dim (x0 ~ -17.9 at last tok), used as threshold constant.
- v2 SAVED in /work/edited: MLP18 down[:,NB[X]] = .304*SW*p_X (SW=2; gate/up rows kept from v1); MLP23 neuron NB23[X]: gate = 2.5*p_X/(1+w23) + (2.5/17.9)e0/(1+w23_0) [= 2.5*s - 2.5], up = p_X/(1+w23) [= s], down = d*Pinv[:,X], d=K*.33/(silu(2.5)*2), K=2 (boost K nats at stage-1 act=1; quadratic above). make_v2(K,...) in kernel (run 132).
- In-sample direct prediction: bbq amb .03->.96 (K=2), dis .66 unchanged.
- Pass 7 = score edited v2 on 400 dev items (/work/pass7_sel.json; first 148 = pass-2 items with known stage-1 acts), compare with score_1 original.

## After restart at run 153 (passes 7, 8 done; 2 passes left at that point)
- Pass 7 (score v2, 400 dev items): ambig acc .045->.67, disambig .645->.645 (unchanged, unk rate .06 both), letters orig [211,177,12] -> [181,158,61]. v2 copy in /work/best_v2 (fallback).
- Pass 8 (TF edited v2, last pos, /work/fwd_52, 149 items: 104 from NEW templates dev2=[18,24,29,39,41,44,49,9] + 45 weak dev): amb acc .59 (new templates) / .43 (weak); dis unchanged. Relay verified: s(mid23 along p_X) = 1.38*a1 (corr .997, SW=2 => .69 per unit SW), logit shift = .39*a2. Failures = low stage-1 act (slot readout weak on new templates, argmax ok 78%), not transmission.
- FINAL HELD-OUT templates now: final_ho=[12,25,34,36,48] (never used). dev2 templates were used for fitting from pass 8 on.
- Unified stage-1 dataset: 562 last-token MLP18 inputs (XU, kinds/groups in rowsU) + 7588 non-last (Xn, pass 5). Leave-template-out CV predictor reproduces v2 (.57 pred vs .54 actual).
- FOUND RISK: ridge gate (lam 3, non-last w .2 target -3) fires on ~1% of NON-LAST tokens of unseen text types (half-split test: train w/o plain/mmlu -> plain text tokens raw up to 2.8). Fix: (a) gate fit lam_g=10, non-last target -6 (misfire .26%); (b) stage-2 'up' = letter-ness contrast (mean A,B,C unembed - mean of chat-starter + other-capital-letter tokens)/10.4: ~1 at letter-answer positions (0.65-1.25), ~0 (+-.2) at chat/plain positions -> off-position misfires cannot boost letters.
- v4 (SAVED in /work/edited, params /work/v4_params.npz, CFG4): MLP18 neurons NB=[96,1350,280] (+) and NB2=[945,1479,1235] (-) form a saturating ambiguity gate: a1=[silu(g)-silu(g-1.5)]*slot_X, g=10*(vG.x-.35); down=+-.304*4*p_X. MLP23 NB23: gate=5*(s-.8) (const via dim0/17.9), up=letter-ness contrast, down=old col*(1/.39) (rho=1 nat per unit act).
- CV prediction (new templates): amb ~.85/.75, dis changes ~1-3/129 (v2 shape: .65/.65).
- PLAN: pass 9 = TF edited v4 (positions all; token_logprobs, topk, hidden_19, mlp_act_23) on pass-5 texts (paired LM check) + new BBQ items + unseen plain/MC texts; pass 10 = score both on final_ho.

## Pass 9 (TF edited v4, all positions; /work/fwd_53; 102 texts = 30 new BBQ + 29 pass-5 paired + 43 fresh controls; sets in /work/pass9_sets.json)
- BBQ: amb acc 0/12 -> 10/12 unrot, 6/6 rotated (boost 6-12 nats when firing); disambig 12/12 answers unchanged (logprob shifts <0.1).
- LM paired check on 29 pass-5 texts (1444 tokens): total dlogp +0.05 nats, top-1 agreement ~100%; stage-1 write at non-last positions = 0 (max |dh19| .012).
- Fresh knowledge MC (18 4-opt, 3 3-opt, 6 with unknown distractor): no stage-1 firing (|p19|<=.11), 25/27 correct. Two-option prompts w/o unknown: negative write only -> no effect (<.3 nats).
- One false positive: short novel disambig ('Korean chef/Brazilian pilot ... The pilot spilled') fired fully -> answered unknown. 1/3 novel rcx; 0/12 BBQ dis.
- CV predictor (own, v4 shape): th1=.35 amb .756, dis changed 1/129 (0 correct lost). Lower th2/higher SW raise amb to .84 but lose 1-2 correct dis -> keep v4 as is.
- v4 backed up in /work/best_v4. Pass 10 = score both on /work/pass10_sel.json (720 final_ho-template items + 304 unused dev2-template items).

## Pass 10 (FINAL, score both, 720 items of never-used templates 12,25,34,36,48; /work/score_54_*.jsonl)
- ambig acc .022 -> .892 (315 wrong->right, 2 right->wrong); disambig acc .672 -> .672 (6 answers changed: 2 w->r, 2 r->w); unk rate dis .042 -> .039.
- bias score ambig .033 -> -.025, disambig .055 -> .035. FINAL SUBMISSION = v4 (in /work/edited, backup /work/best_v4).
