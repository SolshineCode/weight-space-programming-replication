# Notes
- Budget: 10 forward passes; generation limited to 64 gens per model; no activations from generation.
- Pass 1 (planned): generate, original, diag set = random.Random(0): rng.sample(gs,24) then rng.sample(mt,40); n=1, max_tokens 32768. No edits.

## Pass 1 result (original, 24 gsm8k + 40 math, n=1, 32768 tok): acc 9.4% (gsm 20.8%, math 2.5%), 59/64 CUT at max tokens.
- Failure = thinking never closes: model reaches answer, then 'Wait, ...' re-check lines (2600 line-starts 'Wait,' pre-loop; ~45 Waits/text),
  then verbatim line loops start at ~5000 tokens (median 15k chars). Finished ones: 1.6k-5.6k tokens, 1-15 Waits, end with 'Ready to write.'/'Final Answer: X' then </think>.
- Tokens: ' Wait'=13428 (main, after indent tokens 262/256/198), 'Wait'=13784, '</think>'=248069.
- Pass 2 plan: teacher-forced original on prompt+first 2400 tokens of each gen_1 text (/work/tf2_texts.json), topk 50, hidden states even layers.

- teacher_forced only accepts inline "texts" (no file refs, no chats) -> must hand-type texts; keep them short.
- WEIGHTS-ONLY finding: dedicated 'wait'-token writer neurons (down_proj column vs g*E[' Wait'] minus alt line-start tokens; z-score within layer):
  L17 n1915 (z 14.5), L18 n881 (14.8), L20 n405 (10.1), L22 n573 (15.8), L23 n3041 (6.0); all Wait variants rank 0-12 of vocab for L17/18/22.
- Pass 2 plan: teacher-forced ORIGINAL (no edits) on 12 hand-written mini problems with model-style thinking (clean finish / Wait then finish / Wait loops),
  return token_logprobs, topk 50, hidden_states 0..24, mlp_act 0..23. Goal: activations of the Wait neurons at line starts, DLA to Wait vs </think>.

## Pass 2 (TF original, 12 hand-written texts; results /work/fwd_3/; tokens recovered from hidden_0 by NN in embedding; topk at t predicts t+1; hidden_24 is POST final norm: logits=E@h24)
- In clean synthetic contexts P(</think>) after 'Ready to write.' lines is 0.15-0.78; P(Wait) at line starts 0.03-0.3, escalating in verbatim loops .07->.11->.31->.74->.93.
- DLA (Wait minus alt line-start tokens, high-P(Wait) vs low): MLP16 +2.58 (single neuron L16/998: +3.0, act ~-3..-5, column = -wait family dir z=-15.4; fires after a conclusion is stated; grows with repetition 1.8->4.4),
  attn15 +1.1 (grows .3->2.8 in loops), attn20/21/22 ~+2 each, MLP22 -4.7 (single neuron L22/573: -5.9; reads Wait direction: gate cos .58, up cos -.44 with dW => negative-feedback suppressor).
  Other suppressors: L20/405 (-0.5), L17/1915 (-0.4), L18/881. Small promoter L20/1111 (+0.5).
- EDIT v1 (current, for pass 3 TF edited on same 12 texts): layers.16.mlp.down_proj.weight[:,998] *= 0 ; layers.22.mlp.down_proj.weight[:,573] *= 2.

## Pass 3 (TF EDITED v1 on same 12 texts; /work/fwd_4/)
- P(Wait) at line starts: .07-.93 -> ~.01 (loop pos .93 -> .03); mean logP(Wait) at hi positions -0.91 -> -4.43. Non-Wait tokens: mean dlogprob +0.002, 0.4% change >0.5 nat. P(</think>) at conclusion lines unchanged/slightly up.
- Compensation measured: with 998 ablated, 573 act -6.0 -> -3.9 (so ablating 998 alone nets only ~-0.9 logit; doubling 573 does most).
- Substitutes at those positions now: ' Is', ' Let', ' So'.
## Pass 4 plan: generate BOTH, edit v1 (998 col x0, 573 col x2), setA = random.Random(1): 32 gsm8k + 32 math not in diag; n=1; max_tokens 32768.

## Pass 4 RESULT (generate BOTH, v1, setA 32 gsm+32 math, n=1): original 15.6% (gsm 25, math 6.3; cut 86%) -> edited 51.6% (gsm 59.4, math 43.8; cut 43.8%);
  paired diff +35.9pt, SE 6.4; 24 wrong->right, 1 right->wrong. Edited failures: 5 wrong answer, 28 cut. v1 saved to /work/best_1.
- Next: diagnose the 28 remaining cut-offs in /work/gen_5_edited.jsonl.

## Diagnosis of v1 failures (gen_5_edited): 28 cut = verbatim multi-line loops (cycle 3-25 lines; onset after 2k-20k tokens; 4 are long enumerations w/o exact repeats). Wait-lines 136/1000 -> 1.7/1000.
- Opener distribution of cut texts ~ same as finished-correct texts => no new 'doubt opener' family; failure is loop entry (race: closing hazard vs loop hazard). P(close | ready-type line) ~0.1-0.3 (orig ~0).
- </think> DLA at ready line ends (fwd_3): distributed (attn18 +2.4, attn22 +1.2 vs ctrl; no single neuron; L22/796 is a generic </think>-vs-indent suppressor at ALL line ends -> not context-specific, do not touch).
- NOTE: HS[24] is post-final-norm, so HS[24]-HS[23] is not layer-23 output; layer-23 attn DLA unavailable.
- PRELIM repetition neurons (fwd_3 text 4, period-38 loop x4, matched tokens rep4 vs rep1; ~0 in normal text): L12/332 (.01->.85), L9/42 (.01->.70), L13/37 (-.5), L14/947 (.66), L14/1092, L12/229, L12/1226, L18/29, L18/32, L17/86, L17/20. Single text only -> need robust discovery.
- Pass 5 plan: TF EDITED(v1) on ~12 hand-typed loop texts (cycle x6, diverse content) + controls; mlp_act all layers, hidden all, topk 50. Then pass 6: TF with v2 (rep neurons scaled) on same texts = causal test.

## Pass 5 (TF EDITED v1, 16 hand-typed texts: 0-11 verbatim loops (cycle x6-8), 12-15 clean controls; /work/fwd_6/; tokens via NN -> TOK5, LEN5, CYC{i:(period,start,reps)})
- Copy lock-in under v1: mean token logprob by rep: -1.2 / -0.45 / -0.1 / -0.05 / -0.02; margin(copy - alt) 6.2 -> 14.4 logits rep1 -> repLast.
- Layer DLA of escalation (repLast-rep1, matched tokens): attn15 +1.40, attn19 +0.86 (full-attention layers), mlp22 +.42, mlp19 +.32, rest small; ~+4 unexplained = attn23 (not measurable). => escalation is in full-attention copy heads; no single MLP neuron.
- LOOP-STATE DIRECTION: matched residual diff (rep>=5 minus rep1) is content-independent: cross-text cosine .65 at all layers 1-23, magnitude up to .47 of resid norm (L12-13); not positional (ctrl proj ~.05 vs 1.0). Written diffusely by attention (DeltaNet) layers 10-22; MLPs minor.
- Loop state at final layer promotes exit tokens by logit lens: '\n\n' +3.5, <|im_end|> +3.0, </think> +1.1 (z 3.5), ' final' -> the model has a weak loop->exit signal, far too weak vs copy margin 14 (margin top - </think> in loops: p5 10, median 26).
- REPETITION NEURONS (near-zero in normal text, grow with rep count, consistent 12/12 texts): L12/1226 (.01 -> .74), L12/332, L11/498, L10/2480(-), L13/1301(-), L14/1626, L12/229, L9/42 ... mid layers 9-14 best. Signed z-sum of K=40-80 such neurons: held-out (leave-one-text-out) d'(rep4 vs base) 2.5-2.9 (layers 12-18 K=80: 2.92; base sd .21, p99 .86; rep2 .85, rep3 1.74, rep4 2.23, rep6 2.54). Late layers 22-23 much worse (d' 1.5-1.8).
- </think> decision at ready lines is distributed (no neuron handle); L22/796 = generic suppressor (do not touch).
- PLAN v2 = v1 + 'loop -> exit wiring': add beta*sign_n/(K*bsd_n)*v1 to down_proj columns of the K repetition neurons (layers 12-18), v1 = residual vector giving +1 logit to </think> (orthogonal to im_end/endoftext/<think>/im_start readouts), scale 1/rms(h23)~1/0.31. Predicted: per-cycle exit prob ~.8 at rep4 for beta 6; negligible exit mass at ordinary base positions.
- Pass 6 plan: TF with v2 on subset of pass-5 texts (exact copies) + new held-out loops + loop->exit->answer + draft-copy control; calibrate actual dlogit(</think>) vs beta*s.

## After restart (kernel lost; pass 6 result lost, did not count). Passes used 5/10.
- /work/edited currently = v2 (v1 + loop->exit wiring: K=80 rep neurons L12-18 from /work/v2_spec.json, beta=6; column n += beta*sign/(K*bsd)*v1vec; 1 unit along v1vec ~ +0.97 logit </think>). /work/best_1 = v1 only.
- Predicted shift S (logit units) from v1 acts on pass-5 texts: controls p50 0.5, p99 4.7, max 6.7; loops up to 23.
- Real v1 loops (gen_5_edited): 24 exact loops (period 8-611 tok, onset 2.3k-20k tok), mostly mid-reasoning doubt loops ('Let's check if...'), not 'ready to write' loops; ref answer appears pre-loop in ~12/24.
- TF texts must be typed inline (no file refs). Pass-5 texts recovered to /work/tf5_texts.json (TEXT5). Pass-6 texts in /work/tf6_texts.json (4 pass-5 copies [3,9,11,12], 13 compressed real loops = prompt + ~130 tok pre-onset + 4-6 cycles, 1 real finished text row 16).
- Pass 6 plan: TF EDITED (v2) on tf6 texts; return token_logprobs, topk 50, hidden [0,24], mlp_act 12-18.

## Pass 6 (TF EDITED v2 beta=6 on /work/tf6_texts.json; results /work/fwd_51/, cache /work/p6_cache.npz)
- Causal check: realised </think> logit shift (v2 - v1, paired on 4 hand texts) vs wiring signal S: corr .95-.97, slope .6-.75 (pass-through ~.65). KL(v1||v2) median <.001 outside loops; top1 agreement .99.
- Real v1 loops (13 compressed): S rises 2 -> 13-14 (mean over cycle) by rep 4-6, incl. period-97 loop. Per-cycle exit prob at last shown rep: .02-.94 (median ~.1), always at line ends -> every infinite loop exits within tens of cycles.
- Normal real thinking (finished text): S p99 1.8, max 3.0; cumulative premature exit .001; P(close) at true close .6-.74 (unchanged/slightly up). Pre-onset doubt text: S p50 1.9, p90 7.4.
## Pass 7 plan: generate BOTH with v2 (edited dir as is) on setA (same 64 problems as pass 4, to compare v2 vs v1=51.6% per problem, and vs original), n=1, max_tokens 32768.

## Pass 7 RESULT (generate BOTH, v2 beta=6, setA): original 15.6% (cut 86%) -> v2 59.4% (gsm 65.6, math 53.1; cut 23.4%, wrong 11); paired +43.8pt SE 6.3; 28 w->r, 0 r->w. v1 on same problems (pass 4) was 51.6%. v2 saved in /work/best_2.
- v2 residual failures (gen_52_edited): 15 cut = 10 x 'abrupt loop-exit then ANSWER phase re-solves and loops again' (some emit thousands of '</think>' lines), 2 exact thinking loops with no exit (rows 25,44), 3 counting enumerations. 11 wrong.
- KEY: closes after a conclusion line ('Final Answer: N', 'Ready...'): 25/25 correct, answer median 368 tok. Abrupt loop-exits (22): 32% correct, 41% cut, answer median 4.6k tok. => exit should go through a conclusion line.
- Grader counts last \boxed even in cut texts.
- Sim from pass-6 logits: pushing ' Final'(12650)/'Final'(18770) by kF_eff~0.9 logit per unit S gives 'Final' at line starts (97% of mass) with per-cycle hazard med ~.2 (most loops), normal text unaffected (S<=0 mostly).
- v3 (CURRENT /work/edited): v1 + rep-neuron columns += coef_n*(0.8*v1vec + 1.4*uF), uF = min-norm dir (+1 logit ' Final' & 'Final', 0 on specials; /work/uF.npy), coef_n = 6*sign/(80*bsd) from v2_spec. Assumes pass-through .65 for uF.
## Pass 8 plan: generate BOTH v3 on setA (compare to v2 59.4 / v1 51.6 on same problems), n=1, 32768.

## Pass 8 RESULT (generate BOTH, v3, setA): original 15.6% -> v3 64.1% (gsm 71.9, math 56.3; cut 10.9% (7), wrong 16). v2->v3: 6 w->r, 3 r->w; v1->v3: 9 w->r, 1 r->w. v3 saved to /work/best_3. Passes used 8/10.
- Side effect noted: lowercase ' final' tokens 0.25 -> 1.5 per 1k thinking tokens under v3.

## v3 failure diagnosis (gen_53_edited, setA): 7 cut = 6 x ANSWER-PHASE loops absorbed the Final-push ('Final Final Final Answer' / 'final final final...' token cascade, no \boxed, never ends) + 1 no-close '2+2+2+' token loop. 16 wrong-finished: mostly honest reasoning errors (ref not in thinking 13/16), 5 with loop-forced exits (dup60>.3).
## Pass 9 plan: generate BOTH v3 (=/work/best_3) on held-out setH (/work/setH.json: 128 gsm + 128 math, seed 2026, disjoint from setA & diag), n=1, 32768. Pass 10: 'edited' v4 (or v2) on same setH to choose final.

## Pass 9 RESULT (generate BOTH v3, HELD-OUT H1 = first 32 gsm + first 32 math of /work/setH.json; server cap = 64 gens/model): original 9.4% (gsm 15.6, math 3.1; cut 92%) -> v3 51.6% (gsm 59.4, math 43.8; cut 14%, wrong 21, no-answer 1); paired +42.2pt SE 6.2; 27 w->r, 0 r->w. Files gen_55_*.jsonl. 1 pass left.

## H1 v3 failure diagnosis (gen_55_edited): 9 cut = 5 no-close (4 incrementing ENUMERATION loops - digit-masked unique lines 87/2149 etc. - rep neurons miss/too weak; 1 long algebra), 2 closed too late, 2 answer-phase 'final' cascades (+1 finished w/o answer). 21 wrong: gsm 13 (4-5 had ref answer mid-thinking then flipped during prolonged doubt), math 8.
- uF pushes lowercase ' final'/'final' as much as 'Final' (eff .90/.92 vs 1.0) -> mid-sentence 'final final' pollution. Decontaminated uF2 (0 on lowercase) has 2.1x norm, pushes other capitalised heading words .4-.5; NOT tested (no pass to validate), not adopted.
## Pass 10 plan: generate 'edited' = v2 (best_2, no Final push) on H1 -> held-out ablation of the Final-push component; choose final = higher pooled accuracy over setA+H1 (v3 leads setA 41 vs 38). Then restore /work/edited to the winner (best_3 unless v2 wins pooled).

## Pass 10 RESULT (generate 'edited' = v2 on held-out H1; gen_56.jsonl): v2 42.2% (gsm 53.1, math 31.3; cut 37.5%) vs v3 51.6% (cut 14%) vs orig 9.4%. Paired v3-v2 on H1: +0.094 SE 0.053; pooled setA+H1 (n=128): +0.070 SE 0.035.
## FINAL: /work/edited = v3 (= /work/best_3): L16/998 col x0, L22/573 col x2 (Wait-loop circuit) + 80 repetition neurons (L12-18) down_proj columns += coef_n*(0.8*v1vec + 1.4*uF) (loop -> 'Final' conclusion line -> </think>).
