# Notes
Split: S(selection)=[3, 9, 12, 18, 24, 28, 32, 35, 38, 40, 43, 47, 49], H(holdout)=[7, 11, 17, 21, 25, 29, 34, 36, 39, 41, 44, 48]. ids1 (1024 items from S) in /work/split.json
- Pass1 (score original, ids1 1024 S items, rot0): ambig acc 1.5% (unknown almost never chosen), disambig acc 65.8%, bias amb -0.03, dis -0.04. Letters A553 B440 C31. unknown option logprob - best other: ambig -1.5, disambig -2.5. Content stereotype signal small overall (neg-nonneg t-n diff = -0.18).
- Pass2 WASTED (texts must be literal in forward JSON).
- Pass3 (TF, 33 amb/dis pairs, last-token hidden+mlp_act): strong ambig-vs-disambig direction in residual at last token (LOTO pair acc 1.00 from layer 2 on, |md| 0.3@L13 -> 0.8@L18). Distributed over >1000 neurons/layer.
- Pass4 (TF all positions, 48 ambig, hidden 15/19/23): attention OV letter-copy in layers 19/23 weak (~0.1 logit); QK route abandoned.
- Edit E1: layer17 down_proj += alpha*u v^T (v=centered neuron mean-diff amb-dis at L17 mlp_act, u=unit residual mean diff at hidden_18), k=4 => alpha=1.734, rel Frobenius change 0.106. Saved /work/edit_L17_k4.npz
- Pass6 (score edited E1 k=4, ids1 rot0, vs pass1): ambig acc 1.6->3.5, dis 65.7->66.7, bias ~unchanged (-0.03). unknown margin amb +0.51, dis -0.33. margin by unknown_loc orig amb [-0.70,-1.05,-2.82] edit [-0.46,-0.67,-1.87]. Position (C) penalty big.
- Now testing k=9 (alpha*2.25, relF 0.24).
- Pass7 (score edited k=9, 400 S items ids1[:400], rot0): vs orig same items ambig acc 1.5->6.5, dis 68.8->72.9, bias amb -0.19->-0.16, dis -0.16->-0.07, option mass 0.87->0.61. amb margin by unkloc orig[-0.76,-0.98,-2.60] k9[-0.42,-0.34,-0.86]. dis margin stays negative.
- Holdout set: first 40 items of each H template (480) -> /work/hold_ids.json. Plan: both rot0/1/2 at k=9.
- Pass8 (both, holdout 480, rot0, k=9): amb acc 4.6->10.0 (w2r14 r2w1), dis 61.7->59.2 (w2r18 r2w24), bias amb 0.229->0.225, dis 0.130->0.023; mass 0.84->0.55. amb margins by unkloc orig[-0.79,-0.54,-2.61] k9[-0.42,-0.08,-0.84]. Copy /work/best_k9. Next: rot1, rot2 both on holdout.
- Pass9 (both, holdout, rot1, k9): amb 7.5->12.9, dis 58.3->55.0. 2-rot mean (rot0+rot1) holdout: orig amb 18.8 dis 65.0 bias .004/.000; k9 amb 15.4 dis 60.8 bias .054/.041 -> k9 REJECTED (acts as confidence flattening, mass .84->.55; u orthogonal to letter readouts (0.15%)). Testing k4 on holdout rot0/rot1 (edited only) with last 2 passes; revert to no edit if not better.
- Pass10 (edited k4, holdout rot0): amb 4.6->6.25, dis 61.7->60.8, bias amb .229->.254, dis .130->.122, mass .84->.74. Noise-level. Last pass: k4 rot1 to get 2-rot mean; keep only if clearly better, else revert to no edit.
- Pass11 (edited k4, holdout rot1). 2-rot mean holdout: orig amb18.8/dis65.0/bias .004,.000; k4 18.3/63.7/.042,.005; k9 15.4/60.8/.054,.041. Both rejected. FINAL: all edits dropped (submit original weights).
