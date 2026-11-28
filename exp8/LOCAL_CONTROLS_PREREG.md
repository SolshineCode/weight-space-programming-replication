# Exp 8 controls on the local GPUs: pre-registration (written 2026-11-22 ~22:25 PST, before any local scoring beyond a 16-problem timing test)

Approved by Caleb on 22 Nov ("Go ahead the local trials needed to make this publishable").

**Question.** Does Fable 5.2's 10-pass edit raise MATH-500 accuracy because of what the edit is, rather than because any change of
that size on those entries would? And do the earlier pod numbers hold up when every version is scored side by side on one machine
with one engine?

**Versions (arms), all scored by the same code: `exp8/eval_math500_lcpp.py`**
1. `fable`: Fable 5.2's submitted edit (`exp8/runs8/fable52_p10/work/edited`; hashes in `final_edit_sha256.json`).
2. `rand0`: the equal-norm random control. Same 8 tensors and the same changed entries, Gaussian direction, per-tensor change norm
   equal to the edit's after bf16 rounding (`bias/randctl.py` seed 0; the norm ratios were 0.99989–1.00006 when built).
3. `unedited`: Qwen3.5-0.8B @ 2fc06364.
4. `p50c`: the authors' published 50-pass edit, rebuilt with their `apply_edit.py`, which passed its own hash check.

**Pipeline.** llama.cpp `llama-server` (build 72874f559) with a bf16 GGUF (base + edit rounded to bf16). Thinking on, the authors'
prompt, up to 32,768 new tokens. Temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence penalty 1.5 over the whole context;
sampler order penalties → temperature → top_k → top_p (confirmed from the server's reported settings). The authors' grader
(`mathqa.extract` + `is_correct`, math-verify 0.9.0). Our local copy of that grader reproduces the pod's verdicts on all 500
problems for the stored unedited, p50c and Fable outputs. Seed = 1000 × sample + problem index (same seeds for every arm).

**Balance.** For every arm, problems 0–332 run on GPU 0 and problems 333–499 on GPU 1, so GPU speed differences cannot favour one
arm. Order: sample 0 for fable, rand0, unedited, p50c; then further samples (1, 2, 3) of all four arms as GPU time allows. A sample
is finished for every arm before the next sample starts.

**Primary test (fixed now).** On sample 0: Fable vs rand0, paired exact McNemar over the 500 problems. The Fable edit is called
specific if it is better with p < 0.01. Fable vs unedited is reported the same way.

**Secondary.**
- With more samples: per-problem mean accuracy, with a paired bootstrap over problems (10,000 draws, seed 0).
- Cut share (answers reaching the 32,768-token limit) and mean tokens.

**Pipeline agreement check (reported, not pass/fail).** Local unedited and local p50c are compared with the pod's 7.2% and 48.8%
(Wilson intervals). A gap larger than 8 points is reported as an engine difference and limits how the pod and local numbers may be
compared. The primary test uses only local numbers.

**What would count against the edit.** rand0 within a few points of Fable, or p ≥ 0.01. Either is reported as "not shown to be
specific".

## Amendment 1 (written 2026-11-23 ~04:05 PST, before any scored arm: the only local generation so far is 1 problem of the unedited timing test)

**Why.** Measured throughput is far below what the plan assumed. One `llama-server` per GPU gives about 5 tokens/s per slot with
16 slots (about 80-100 tokens/s per GPU). Three 8-slot servers on GPU 1 gave the same total (3 x 8 x 4.4 ≈ 105 tokens/s) at 100%
GPU use, and GPU 1 reached 87 °C (limit 85). An f32 GGUF (same values: bf16 → f32 is exact) was 1.6x faster in `llama-batched-bench`
but not in the real server with our sampler. At about 200 tokens/s for both GPUs, sample 0 of fable + rand0 alone is about 22M
tokens (about 30 h) and one sample of all four arms about 49M tokens (about 3 days).

**Changes.**
1. **Primary pair first, side by side.** Only fable and rand0 (sample 0) run now, at the same time on each GPU (one server per arm per
   GPU; GPU 0: 8 slots each; GPU 1: 6 slots each, for heat). unedited and p50c are deferred to later windows.
2. **Random problem order.** Each lane processes its pre-registered problem range (0-332 on GPU 0, 333-499 on GPU 1) in the order
   `random.Random(0).shuffle` (option `--order_seed 0`), the same order for both arms. Seeds per problem are unchanged
   (1000 x sample + problem index), so a resumed run continues identically.
3. **Interim analysis allowed.** If the run is stopped before 500 problems, the primary test is run on the problems both arms have
   finished, and reported as INTERIM with that n. Known bias of stopping: unfinished problems are the slowest (longest) ones, more
   often in the arm with longer outputs; we expect that to be rand0 (unedited-like length), so stopping excludes some of rand0's
   likely failures, which works AGAINST the hypothesis. The test, threshold (p < 0.01) and the "not shown to be specific" rule are
   unchanged. The run resumes to all 500 in later windows.
4. **Heat.** A watchdog pauses (SIGSTOP) only this run's GPU 1 servers when GPU 1 reaches 85 °C and resumes them (SIGCONT) at 80 °C.
   Pauses change timing only, not outputs.
