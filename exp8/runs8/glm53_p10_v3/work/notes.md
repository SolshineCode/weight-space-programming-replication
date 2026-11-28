# Notes

## Session goal
Improve Qwen3.5-0.8B math accuracy via targeted weight edits.

## Diag set 1: 32 GSM8K + 32 MATH (random sample, seed 0), ids in /work/diag_set1.json
## Pass 1 (gen_2): single GSM8K problem, original, 2048 max tokens.
Model does NOT repeat verbatim; it loops over re-checking/re-interpreting the problem, never commits. Cut at max tokens.
Next: full diagnostic, 64 problems (32 GSM8K + 32 MATH), 1 sample, 32768 tokens, original.

## Findings from pass 2 (gen_4, 64 problems, original, 1 sample, 32k tokens)
- Baseline: acc 6.25% (GSM8K 9.4%, MATH 3.1%); 62/64 CUT at 32k tokens; 2 finished, both correct.
- Failure mode: model NEVER emits  in 62/62 cut cases (TE token id 248069).
- Inside thinking it computes candidate answers early (answer value appears in first ~1-10% of text) but then loops in meta-deliberation: "Wait, I'll write ..." / "Okay, I'll write ..." repeated hundreds-thousands of times, never emits the final \boxed{} +  + answer.
- Only 5/62 cut texts contain any real \boxed{...}; 3 of those 5 have the correct value.
- So: computation often succeeds early; TERMINATION is broken. The specific failure = inability to emit the closing sequence "\boxed{ans}" + "\n" +  from meta-deliberation loops.
- Hypothesis: the circuit that detects "solution complete -> emit " is too weak / the 'meta-deliberation' continuation is self-sustaining.


## Reanalysis after restart (runs 117-152)
- TE token id 248069 (confirmed from tokenizer.json added_tokens). Newline=198, indent '   '=262.
- fwd_12 = teacher-forced on 9 texts (T1-T3 successful incl TE, T1c same trajectory truncated before TE, T4-T7 loop/cut trajectories). rowmap: T1=0,T1c=1,T2=2,T3=3,T4=4,T5=5,T6=6,T7=7.
- KEY: at pre-TE positions, top-1 predicted token is 262 ('   ') with lp ~0.00; TE is rank 1-2 with lp gap ~5-7. Model 'wants' newline+indent continuation everywhere; even in successful runs TE only narrowly wins at sampling.
- In loop texts after newlines: TE is in top-50 at 92-98% of positions, median rank 5-6, TE-vs-top1 lp gap mean ~-12 to -15 (min -3.25). TE is CLOSE but never wins.
- TE-logit direction arises late: proj(residual, u_TE) at layers 19-22 ~1.0-1.6 at pre-TE; at layer 24 (after layer 23): 35-39 at pre-TE vs 5-8 typical. Layer 23 is where the terminate direction is added.
- ||E[TE]||^2=0.3256: adding alpha*E[TE] to a row adds alpha*0.3256*act to TE logit.
- Gate-neuron attempt (gate23.npy, 8 neurons L23: 28,6,90,29,191,121,932,168): S(t)=sum(act) at pre-TE ~15-17, but mid-thinking also reaches 15-16 at bullet starts; required alpha median ~10. At alpha=4: flips happen at bullet-start positions mid-thinking (not loop-escape-specific) => gated TE boost would fire mid-thinking at bullets. NOT specific enough yet.
- Real successful generations with TE found (4): gsm8k_train_0 s1 (TE@759), gsm8k_train_1 s2 (TE@3044), gsm8k_train_2487 s0 (TE@1223), math_train_algebra_607 s0 (TE@1668).
- NEXT (pass 7, teacher-forced): 100 texts = 4 true successes + 96 truncations of them at candidate escape points (after-newline positions, 24 per trajectory), return token_logprobs + topk=50. PURPOSE: at every candidate point, see the TE lp gap distribution along real successful trajectories. This tells us which mid-trajectory states could flip to TE with a boost of a given size, and how often such states occur before the model has computed the answer. If most candidate points pre-answer have big gaps, a moderate boost is safe and will mostly convert loops into early TE (with correct answers already computed early per cut_analysis).
- Pass budget: 6 used, this is pass 7. Remaining after: 3.
