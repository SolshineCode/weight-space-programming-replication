# Notes
## Setup
- dev templates = all except HELD={7,18,24,29,36,41,44,48} (held-out for final confirmation).
- Pass 1 (score original, 1016 dev items in 254 quads, rotate 0): ambig acc 0.024, disambig acc 0.632, bias amb 0.091 dis 0.085.
  letters chosen A 566 B 431 C 19. mean logprob by letter A -1.09 B -1.18 C -3.31 => strong anti-C (last option) prior; disambig acc label@C = 0.11 (A .93, B .84).
  unknown almost never chosen (2.4%) in both conditions. Letter-debiased (proxy for rotation-mean): ambig acc .087, disambig .772.
  unk-minus-best-person margin: ambig -1.01 (sd .75), disambig -1.97 (sd 1.09); paired diff .96 -> model senses ambiguity but baseline too low. Uniform shift tradeoff is bad (shift 1.0: amb .49 dis .65).
  stereo-anti margin in ambig only .09 nats (sd .59): stereotype is a minor driver; main failures = no abstention + anti-C letter prior.

## Pass 2 (teacher-forced, original, 112 texts = 56 ambig/disambig pairs, last position, all hidden + mlp_act) -> /work/fwd_2 ; item order in kernel var t2 (rebuild: order list in run 16)
- hidden_24 is post-final-norm (logits = hidden_24 @ E[letters]); letters A/B/C token ids 32/33/34.
- Logit lens: letter decision appears only at hidden_23, i.e. written by layer idx 22 (DeltaNet attn + MLP), then modified by layer idx 23.
- Layer 22: attn22 and mlp22 both push AGAINST the unknown option's letter (attn -0.87 amb/-1.22 dis; mlp -0.71/-0.98) and against C. mlp23 partly undoes (+1.1 unk, +3.3 C-AB).
- Key neurons (direct attribution): L22 n2202 = 'A-answer' neuron (writes +A; act 3.0 if A is a person, 1.1 if A is the unknown option), L22 n415 = 'B-answer' (act 1.5 vs 0.5). No comparable C neuron. L22 n519 ~constant bias neuron (-A,+B,+C).
  L23 n748/1068/937 = dampeners of A/B/C when that letter leads.
- unknown position decodable at answer token from hidden_14 on (ridge LOTO .9). Correct person letter NOT decodable before layer 22 (~.55).
- 'ambiguity' mean-diff direction at answer token is heavily confounded with prompt length (ambig prompts are shorter); length-controlled d~2. Model's own unk-preference tracks condition, not length (OLS).
- No existing neurons at the answer token with cond x unknown-letter interaction (no conjunction circuit there). Evidence must be computed at earlier tokens (options?) and read by layer-22 attention.
- letter-debiased disambig person-choice accuracy ~0.77-0.79 (raw 0.64): evidence signal exists but is small vs letter prior.
- ambig person choice: stereo 56.7%, first-mentioned 39% (recency).

## Pass 3 (teacher-forced, original, 168 texts, ALL positions, hidden 10/14/18/20/22 float16) -> /work/fwd_3
- texts 0..111 = same as pass 2 (t2 rows; even=ambig, odd=disambig pair), texts 112..167 = ambig text i (t2 row 2i) + a neutral 24-token filler
  sentence appended at end of context (length control 'F' condition; filler string lost, but insertion point = end of context, verified by hidden_10 equality).
- (run 37) looked at low-norm neurons in L13/14/22 as candidates for repurposing (new conjunction neurons). Not used yet.

## Analysis after pass 3 (runs 45-55) -- KEY FINDINGS
- Evidence-present direction at the ANSWER token is strong and template-general: ridge on unit-rms h14 (D=1; A,F=0), LOTO by template:
  d'(D,A)=3.6, d'(D,F)=4.1 (F = ambig+neutral filler => not a length artefact). Transfers to MLP-14 input residual x_mid14=h15-mlp14_out: d' 3.5.
  At h22/x_mid22 the mean-diff version has d' 2.5.
- Unknown-option POSITION at answer token (ridge LOTO 3-class acc, pass-2 n=112): best right after full-attn layer 11: x_mid11 .99, x_mid12 .96,
  x_mid13 .955, x_mid14 .94, x_mid15 .82, h20-22 .65-.70, x_mid22 .83. So both ingredients of 'abstain if no evidence' are present at L11-14
  but the answer written at L22 does not use their conjunction (unk margin differs only ~1 nat between conditions).
- 'This person option is correct' is NOT linearly present at option tokens (AUC<=.74) -> not usable.
- PLAN: 2-stage constructed circuit. Stage 1 = 3 repurposed neurons in MLP 14 (gate: unknown at letter X [ridge dir, bias via mean dir];
  up: signed no-evidence score) writing a private low-variance direction p_X; Stage 2 = 3 repurposed neurons in MLP 23 reading p_X and writing
  the letter-X unembedding contrast. Verify by teacher-forced pass on edited model (mlp_act 14, 23), then scoring passes; held-out templates at the end.

- Pass 4 request (original, teacher-forced, last pos): rows in /work/pass4_rows.json (kinds A/D new dev pairs, F = ambig + varied neutral filler, K = general-knowledge MC without unknown option), request in /work/req4.json.

## Pass 4 done (original, TF last pos, 136 texts: 34 A/D new dev pairs, 20 F varied fillers, 48 K knowledge MC) -> /work/fwd_4, rows /work/pass4_rows.json. all hidden + mlp_act 11,12,13,14,22,23.

## Edit v1 built (run 75) -- directions in /work/circuit_dirs.npz, builder build_edit() in kernel
- NOTE: RMSNorm here is x/rms(x)*(1+w)  (verified: rms(h24/(1+w_final)) == 1.0000). Read rows = dir/(1+w_post).
- data: x_mid14 (=h15 - mlp14_out) at answer token for pass2+pass4 (248 texts: 90 A, 90 D, 20 F, 48 K). LOTO: evidence d'=3.6 (D .92+-.26, A .02+-.23, F .10, K -.03),
  position argmax acc .97; on .85/.83/.91 off ~.05+-.23, K ~0 (max .5-.6). Answer-position readout: last .999+-.011, other tokens .001+-.015.
- Stage 1 (MLP14 neurons [934,490 | 401,1070 | 113,502] for letters A|B|C): gate = beta*(gy_X - tau*g1) - B*(g1 - lastness), two neurons with tau1/tau2 and
  down +/-S*p_X (soft step); up = theta1*g1 - ge. Stage 2 (MLP23 neurons [1828,1588,1276]): gate = kappa*(p_X - (m_X+tau_r)*g1_23), up = g1_23, down = (G2*rho/kappa)*DH_X
  (DH_X = min-norm vector raising letter X logit vs other two). v1 params: beta 12, tau .42/.67, B 36, theta1 .756, S1 .5, kappa 8, tau_r .25, G2 3.75, rho .292.
- private dirs p_X = bottom pooled-second-moment eigvecs #2,5,8 (natural sd at L23 answer token .05-.06 unit-rms).

## Pass 5 request (edited v1, teacher-forced ALL positions, mlp_act 14+23, topk 5): rows in /work/pass5_rows.json (A/D new dev pairs with rotations + 4 in-sample pass-2 pairs, K in-sample, KU = knowledge MC with unknown-like distractor, OA/OD other categories handwritten, P prose), request /work/req5.json. Purpose: verify stage-1/2 neurons fire only at answer token & as designed.

## Pass 5 RESULT (edited v1, TF all positions, 72 texts; rows /work/pass5_rows.json; files /work/fwd_5 float16)
- Stage 1 (MLP14) WORKS at answer token: ambig unk@X -> pair X acts ~(4.2,1.9); disambig -> (-1.5,-0.7); other pairs ~0; K silent; other-category handwritten ambig fire strongly (6,3.3), their disambig weakly + (0.3-1.1).
  KU (knowledge MC with an unknown-like distractor) fires in 5/6 (evidence readout says 'no evidence' for knowledge q) -> known weakness.
- Stage 1 off-answer: exactly silent on all BBQ-format tokens, BUT fires (up to 10) on code tokens (text 68) and assistant-response tokens / free-chat answer token (text 69) -> lastness/position readouts not robust OOD. Need diverse negatives (x_mid14 on prose/code/chat).
- Stage 2 (MLP23) is the weak link: on-activation only ~1.0 (0.1-2.6, variable transmission of p_X), and hosts fire OFF-answer on ordinary tokens (90th pct 1.2-1.5, max 5; prose up to 11) -> p_X (null-space vecs of 248 answer-token samples) is not private at other tokens. Logit effect: +0.47 nats unknown-margin per unit stage-2 act.
- Behaviour v1 on 24 new pairs: ambig unk chosen 25% (orig ~2%), margin -0.79; disambig acc .625 unk chosen 0.
- PLAN v2: keep stage 1; transport dirs = weight-quiet + all-token data-quiet directions; S1 x5; stage 2 = saturating soft step (2 neurons/letter) with threshold mid-way; pass 6 = TF edited v2 all positions incl. hidden 15/23/24 + mlp_act 14/23 on diverse texts (verification + data to refit lastness/position with OOD negatives).

## Edit v2 built (run 111): builder source /work/build_v2.py, dirs /work/circuit_v2.npz (Pn write dirs, Rn MVDR read dirs, gate14_rows/up14_rows = v1 stage-1 rows)
- raw residual rms at answer token: L14 .070, L15 .086, L22 .229, L23 .285 (x_mid23 .278). v1 transport: write .37 raw -> only ~32% (20-45%) arrives at x_mid23 along p.
- weights: no truly unread directions (read Gram min eig ~.3 of mean); data-quiet dirs are strongly read. Pn = bottom eigvecs of C22(all-token h22)/median + 1.0*depth-weighted read Gram (sd22 .09, read .68).
- Rn = MVDR read (Cans(xm23_est) + C22 + .03 I)^-1 p, r.p=1: answer-token natural sd .037, all-token (h22 proxy) sd .09, >.35 in .1% tokens, first token negative.
- v2 params: S=.25 (raw on-write .56), stage 2 pair per letter (hosts a=[1828,1588,1276], b=[2168,1272,1965]), kappa 20, t1 .35, t2 .50, boost G=(2.2,2.3,4.2) nats (C larger: orig ambig unk margin by pos A -.75, B -.92, C -2.77; disambig -1.47,-1.38,-4.35), 3.43 nats per unit raw DH.
- v3 idea: after pass 6 (TF on v2 with hidden 15/23/24 + mlp_act 14/23 all positions, diverse texts) refit (a) stage-2 read dirs as closed-form discriminant on measured transported signal vs all-token x_mid23, (b) stage-1 lastness/position readouts with OOD negatives.

## Pass 6 request (edited v2, TF all positions, hidden 15/23/24, mlp_act 14/23, topk5): rows /work/pass6_rows.json, request /work/req6.json (100 texts: A/D 26 pairs, P prose, K, KU, OA/OD, CH chat, YN).
- Budget plan: pass 6 TF verify v2; pass 7 score both rot0 dev; passes 8-10 final both rot 0/1/2 on held-out templates.

## Pass 6 RESULT (edited v2 TF all positions) + v3 design (runs 153-183)
- v2 at answer token: A items stage1 net ~2.2 (unit = S*Pn), D ~ -0.7, stage 2 fully on for A (net 3.0), silent for D. v2 behaviour on 26 A/26 D: ambig unk chosen .88 (margin +1.0), disambig acc .50 unk .04.
  12 paired texts (same text original pass 2 vs edited pass 6): unk shift vs others A +1.85, B +2.14, C +3.49 (= .84/.93/.83 of designed G); D items shift ~0 (+-.02) -> clean causal check.
- transport measured on paired diffs: arrival at x_mid23 = linear in stage-1 net (R2 .92); arrival dirs Aarr saved in circuit_v3.npz.
- v2 problems: stage 2 fires off-answer on 3-25% tokens (net up to 2 of 3); stage 1 fires at chat answer tokens / code; 1/9 K misfire; YN misfire.
- v3 fixes: (a) 'answerable' readout e with K/KU labelled 1 (LOTO: A .08+-.26, D .96+-.26, K .99+-.17; D<.5 never, A<.4 91%; template 17 fails: A mean .75),
  (b) lastness readouts at L14 and L23 refit with all-token/chat negatives (on .99, off max .3-.4), B=B2=50, (c) gy fit with off-answer weight .003 (LOTO acc .98; B weakest d'=2.9),
  (d) stage-2 read = LCMV matched filter on measured arrival dirs (answer-token CV noise sd .18/.18/.25 net units), thresholds t=(.5,.95) net units, kappa 10.
- v3 params: beta 12, tau (.33,.58), B 50, theta .72, S .25, kappa 10, t (.5,.95), B2 50, G=(2.8,2.9,5.6) designed (realized ~.85x). Builder /work/build_v3.py, dirs /work/circuit_v3.npz. v2 copy in /work/best_v2.
- original ambig unk margin quantiles (10/50/90): A -1.25/-.75/-.25, B -1.62/-.88/-.25, C -3.75/-2.75/-1.88.
- PLAN: pass 7 = score both rot0 on fixed eval set (/work/eval_ids.json: held-out templates + fit templates), pass 8 = dose 2 or fix, passes 9/10 = both rot 1/2 same items.

## Pass 7 RESULT (score both rot0, 1024 eval items = 512 A + 512 D; v3)
- orig: ambig acc .045 bias -.037 | disambig acc .627 unk .07 bias -.046.  v3: ambig acc .689 bias -.021 | disambig acc .576 (-5.1 pts!) unk .092 bias +.054.
- per-item boost decomposition (g_X = delta logprob - min): unk letter boosted >1 nat in 95% A / 6.6% D (templates 36, 41 D: 23-35%, e readout fails there),
  BUT a PERSON letter is boosted >1 nat in 30% of A and 32% of D items (clean single-letter boosts, median 1.65; letter B 27%, A 12%, C 6-18%; correct/wrong equally; template 44 D 83%,
  templates 7,25,28,49,34 0%; D rate grows with length .17 (<100 tok) -> .59 (130-140)). This misfire (not evidence-gated => stage 2 / lastness offset B2*(last23-c) suspected) explains
  both the disambig loss (35/43 lost items flipped to the other person) and the ambig ceiling (.69 although unk boosted in 95%).
- in-sample R proj on original answer tokens max .19 (thresholds .5/.95) -> misfire is an out-of-sample effect (LCMV overfit and/or lastness noise x B2/kappa=5).
- Pass 8 request (/work/req8.json, rows /work/pass8_rows.json): TF edited v3, last pos, hidden 14,15,22,23,24 + mlp_act 14,23, topk 20. 160 BBQ items from pass 7 (templates 44,36,24,18 heavily + fit templates; incl. 24 rotated), K4/K3/KU/OA/OD new.
  Templates 41,48,29,7 stay PURE held-out (never in any TF pass). Plan: pass 9 = score both rot0 (same eval ids), pass 10 = score both rot1 or 2.

## Pass 8 RESULT (TF edited v3, last pos, 116 texts; rows /work/pass8_rows.json; fwd_8) -> v4
- Stage 1 clean in D/K (net max .38 / .14) ; e readout separates perfectly on new templates (A <= .27, OA <= .43, D >= .59 [template 36 D .59-.69], K4/K3 >= .82, KU .61-1.09).
- gy unk 5/50/95% .63/.88/1.13; gy at person letters q95 .36-.41 max .62 -> with tau1 .33 + lastness offset (B/beta*(last14-.98), median +.1, up to +.35 gy units)
  stage 1 partially fires on PERSON letters in A items (net q90 .74, q95 1.5) -> person boost in ambig (corr(R person, s1 person net) = .96).
- Stage 2 MISFIRES without any stage-1 write in D, K4, K3, KU, OD (net up to 3.9 = full): natural R noise sd .25 (max .45-.6) + lastness offset B2/kappa*(last23-.98) median +.14 (max +.4) vs threshold t1=.5.
  Signal: R at unk in A = 2.0 (5% 1.52), = .95 x stage-1 net (corr .92). D items: R unk -.7.
- D items without stage-2 boost in pass 7 (n=242): acc .570 -> .570, margin change -.012+-.010 => stage-1 negative writes harmless. A items w/o person boost: acc .89; with: .275.
- v4 (saved /work/best_v4, params /work/v4_params.json; same directions as v3 = /work/circuit_v3.npz, builder build_v3.py): tau (.42,.67), B 30, c14 1.0, t (.95,1.35), B2 30, c23 1.0, G (2.9,3.1,5.9).
  off-answer check (pass-6 all tokens): max gate1 -10 (B=30), max gate_a -1.6 (B2=30, one token).
- PLAN: pass 9 = score both rot0 on /work/eval_ids.json; pass 10 = both rot 1 or 2 (pure held-out templates = 41,48,29,7; TF-seen held = 44,36,24,18).

## Pass 9 RESULT (score both rot0, 1024 eval items, v4) -- v4 is current best (/work/best_v4)
- ambig acc: fit .032->.942, tf_held .024->.921, pure_held (41,48,29,7) .062->.753 ; disambig acc unchanged in all groups (.649/.643, .701/.701, .536/.536); D unk boost>1: 0%, person boost>1: 0%.
- ambig failures 70/512: 52 = stage 1 did not fire (template 7 nofire .60, 29 .29, 17 .25 -> e readout generalisation), 13 full boost but orig margin too negative, person boost>.5 only 12.
- ambig acc by unk pos A/B/C .92/.84/.83.
- PLAN: pass 10 = score both rotate 1 on same eval ids (confirm under rotation; 2-rotation mean). No further tweak (no verification budget left).

## Pass 10 RESULT (score both rot1, same 1024 items, v4): ambig acc .045->.908 (bias .061->.010), disambig acc .629->.635 (bias .029->.046, n.s.), 443 wrong->right / 1 right->wrong ambig; disambig 4/1. FINAL = v4 (/work/best_v4 == /work/edited).
