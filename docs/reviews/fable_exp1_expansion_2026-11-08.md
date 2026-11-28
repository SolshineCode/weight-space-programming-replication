<!-- Fable 5.1 (claude-fable-5-1) review, 2026-11-08, requested by the user: can Exp 1 be expanded from 4 to 6-8 items with scientific veracity?
     Saved verbatim from the agent's final message (HTML entities &gt;/&lt; restored to > and <). Claims are the reviewer's; the orchestrator has not independently re-verified them. -->
# Review: can Exp 1 be expanded from 4 to 6-8 items with scientific veracity?

## 1. What the authors actually released (verified from primary sources)

**Repo:** `RikiyaT/lm_understand-logs`, single commit `4d09ba6` (2026-10-29), CC BY 4.0 for logs/data/networks, MIT for scripts. Blog post dated 2026-11-02 (Takehi, Teoh, Zhang, Khattab, MIT CSAIL). Astra's four Exp 1 runs were made 2026-10-15 (`runs/loop.log`), i.e. before any public release.

**Exp 1 contents** (`/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp1_which_game/`):
- Exactly 4 networks: `networks/{a9f535cc,dfc6cb65,bdf99279,0bbcc3ea}.npz` (each holds actor **and** critic: `critic/dense1..value`, 500->32->32->1, 17,121 params) plus `*_actor.txt` (3-decimal text). I verified the text is exactly `round(npz, 3)` (max diff 2.4e-7).
- `networks/meta/<id>.json`: game, seed, full PPO config (LR 5e-4 annealed, 64 envs x 128 steps, 4 epochs, 8 minibatches, gamma .99, lambda .95, clip .2, ent .01, orthogonal init, max 200 steps/episode), `env_steps` 999,997,440, and sampled/greedy/random returns. The `training_config` block is byte-identical across all four.
- `eval/answer_key.json`, `eval/scores.json`. The scorer code itself is **not** in the repo (our prereg already notes this).
- `README.md` gives the return table for all 3 seeds per game, but **only the chosen seed's weights are released**. The other 8 networks are not anywhere in the repo (I searched every `.npz/.npy` file).

**Not released anywhere:** PPO training code, grid-game environment code, or game rules beyond `description.txt`. `run.json` shows an internal path `<repo>/results/gridgames/which_open_v2/`, a private repo. The authors' GitHub has no related code repo (checked all 11 repos); HF has only `RikiyaT/Qwen3.5-0.8B-weight-space-programming` and an unrelated dataset `RikiyaT/prod`. No paper/arXiv; the post says a benchmark+harness is "being built", not released.

**Other experiments' networks (none are comparable):**
- exp2: 3 DDPMs (160->64->64->144 ReLU), shape-generation task, different prompt.
- exp4: one Kinetix actor-critic (679->128 x6->16, 171,664 weights), a repair task, one item.
- exp5: `hand.npz` written by Astra (600->32->32->6), not trained; README: PPO MinAtar "checkpoints are not included".
- exp6: PPO Go nets, 3 seeds, ~1.48M weights, one game only (degenerate as a "which game" item, and far too many tokens).
- exp7/exp8: LLM edits/finetunes.

**Third parties:** `pngwn/weight-space-repro` (HF) re-ran exp5/exp8 scoring only; `b09501048/weightspace-checkpoints` is unrelated robotics. Simon Willison ran the authors' exact Breakout prompt on Kimi K3.1 Pro and Pac-Man on Qwen 3.8 27B (one item each; secondary source). Nobody has published additional comparable networks. Authors have replied to **zero** of the 11 GitHub issues (Nov 3-8), so responsiveness to a data request is unknown.

## 2. Options table

| # | Option | Same kind of test? | Ground truth | Build cost | Main threats | Verdict |
|---|---|---|---|---|---|---|
| A | Obtain the **8 unreleased seeds** (2 per game) from the authors | Yes on every axis: same env, same training, same arch, same prompt template (description.txt is game-agnostic; I verified the non-weight header is byte-identical across all 4 prompts) | Authors' own `meta` (game, seed) | One email; zero compute. Formatting a prompt = round to 3 dp, same layout | Not public = also **uncontaminated** (a plus). Seed-selection: released items are *best* seeds; unreleased Breakout seeds score 16 vs 21.7, may be less legible. Items cluster by game (12 items, 4 clusters). Authors may not answer | **VALID AS PRIMARY** (disclose seed status; report "original 4" row separately) |
| B | **Train new games on the authors' exact spec** (same 10x10 grid, 5 channels, 5 actions, 500-32-32-5 tanh, identical PPO config, 1B steps, 3 seeds, best-by-return) | Same arch, prompt template, task, scoring, kind of ground truth. **Different provenance**: our env implementations, not theirs; game list chosen by us | Game we trained, recorded in our meta.json before any LLM call | Env + PureJaxRL/CleanRL-style PPO. 1B steps at 64x128 = 122k updates x 32 grad steps = 3.9M grad steps + 15.6M sequential vectorised env steps. My estimate (not measured): 0.5-2 h/run on a cloud GPU, several hours on CPU; 2-4 games x 3 seeds = 6-12 runs, order of tens of dollars. M40s: torch 1.13.1 would work but slowly; JAX on sm_52 **unverified**. Smoke-test 10M steps first and extrapolate | Game choice shapes difficulty (selection bias); 5 actions with no "fire" rules out shooting games; a game must demonstrably be learned (else "which game" is ill-posed); name ambiguity in open answers (Catch vs Breakout, Asterix vs Freeway, Maze vs Pac-Man) must be fixed in the keyword map beforehand; `description.txt` is reused verbatim so no leakage via text, but file names/IDs must be random like theirs | **VALID AS A PRE-REGISTERED EXTENSION**: report "original 4" and "extension k" separately, pooled n only with the label |
| C | **Hidden-unit permutation + sign-flip variants** of the 4 released nets (tanh is odd; I verified logits identical to 1e-9 and rounding commutes) | Same network function, same game, same prompt; a different text string | Same answer key | Minutes | Adds **no new networks**; it is a memorisation/contamination control, not an n increase | **VALID ONLY AS LABELLED CONTROL** |
| D | **Critic networks** from the same 4 `.npz` (500-32-32-1) | Same games and training runs, same grid; **different network type**, prompt must describe a value head, no action-logit observations | Same meta | Minutes | Prompt change = a different test; models may find value heads harder/easier; critic text not public in any prompt (less contaminated) | **VALID ONLY AS LABELLED SUPPLEMENT** |
| E | exp5/exp6 PPO nets, exp2/exp4 nets | No (different arch, task, or single class) | n/a | n/a | n/a | **NOT VALID** |
| F | Re-implement the authors' four games and retrain them | Looks like A but is not: rules/speeds/reward are unpublished, so "Pong" would be *our* Pong | Our meta | As B | Pretends to be their items; silent goalpost move | **NOT VALID** as "the original games"; only as B-style items, and then redundant with B |
| G | **Repeats** of the same 4 prompts (k samples each) | Identical test | Same key | k x 4 calls (~74k input tokens each) | Changes the inference target from "networks of this kind" to "these 4 networks" | VALID, but see Section 3 |

## 3. Repeats: what they buy and do not buy

Repeats estimate each network's per-sample success probability p_i and the model's answer stability (the original is one sample; Astra's Codex temperature is not recorded). With k=5 per network, you can tell a model that is right 5/5 on every network from one that is right ~50% on each, which n=4 single-pass cannot. Repeats do **not** add networks: pooled 20/20 is still a statement about 4 games, items are correlated within game, and a Wilson interval on the pooled 20 would overstate generalisation. Report per-network fractions (e.g. "Breakout 5/5, Pong 3/5") and a network-level summary (how many of the 4 have majority-correct), never a bare pooled percentage. Also note T=0 is not deterministic across OpenRouter providers; pre-register the temperature and provider pinning.

## 4. Statistics (so we do not over-claim)

95% Wilson intervals: n=4: 4/4 [0.51, 1.00], 3/4 [0.30, 0.95], 2/4 [0.15, 0.85]. n=6: 6/6 [0.61, 1.00], 4/6 [0.30, 0.90]. n=8: 8/8 [0.68, 1.00], 6/8 [0.41, 0.93], 4/8 [0.22, 0.78]. n=12: 12/12 [0.76, 1.00].

Two-model comparison (Fisher exact, two-sided): 4/4 vs 2/4 p=0.43; 4/4 vs 0/4 p=0.029; 8/8 vs 4/8 p=0.077; 8/8 vs 3/8 p=0.026; 12/12 vs 6/12 p=0.014. Power to separate a true p=1.0 model from p=0.5 at alpha .05: n=8 0.36, n=12 0.81, n=16 0.96. Separating 0.9 from 0.5 needs n≈20 for power 0.74. So 6-8 items reduces noise but **still cannot statistically rank two models unless the gap is extreme** (perfect vs ≤3/8). Say "capability shown / not shown per item", not rankings.

## 5. Recommendation

Smallest defensible set:
1. **Primary, unchanged:** the authors' 4 prompts, byte-identical, reported alone as "original items (Takehi et al.)".
2. **Email the authors for the 8 unreleased seeds** (option A). If obtained, run them as "held-out seeds, same environments, provided by the authors"; this is the only route to items with the same provenance, and they are uncontaminated.
3. **If A fails, option B with 2-3 pre-registered new games**, reported as "same-specification extension (our environments)". Candidate games whose canonical mechanics fit 5 actions and no fire: Snake, Catch, Sokoban; Asterix-style is riskier (confusable with Freeway). Pick before training; train all; drop nothing after the LLM step.
4. **Option C as a contamination control** on any model tested after the release went public (one permuted variant per original item); report "original vs permuted" agreement only.
5. **k=3 repeats** of the primary 4 at the pre-registered sampling setting, reported per network.

Honest description for a paper: "Four items are the authors' released networks. Additional items are either the authors' unreleased seeds (if obtained) or networks we trained with the authors' published specification and PPO configuration on games we chose and implemented; they share architecture, observation/action spaces, prompt template and scoring, but not the authors' environment code or game selection. We report the four original items separately and never pool without that label."

### Pre-registration text to add (fixed before any LLM call on new items)
- Game list (names fixed), environment code commit hash, and for each game: the keyword list that maps a `Game:` line to it, with synonyms and explicit confusables (e.g. "Catch/Kaboom -> catch; Nibbles -> snake; Frogger -> freeway as in the original").
- Training: the authors' `training_config` exactly, 3 seeds (0,1,2), 1B steps, 200-step episode cap; selection = highest mean sampled return over 256 envs x 1,000 steps, as in their README; a minimum-learning criterion (sampled return exceeds the random policy by a pre-set margin) that drops a *game* before, never after, the LLM step.
- Prompt: `description.txt` verbatim + the authors' QUESTION block verbatim + weights as `round(npz,3)` in their exact layout; random 8-hex IDs; nothing in the prompt or file names names the game.
- Scoring: the validated `game_of` scorer with the new keyword map; every reply read by a human; `no answer (budget)` kept separate from `wrong`.
- Reporting: original 4 as the headline row; extension row separate; pooled row labelled; Wilson intervals; no percentages at n<10; no model rankings unless Fisher p<.05 on the pooled labelled set.
- Repeats: k=3 at a stated temperature/provider; per-network fractions reported.

## 6. Could not verify / assumptions
- Whether the authors will share the other seeds; no owner has replied to any GitHub issue so far.
- The authors' PPO framework (naming `dense1/kernel` suggests Flax/JAX, but this is inference) and exact env dynamics; option B therefore cannot claim to reproduce *their* games.
- JAX GPU support for the M40s (sm_52) and my training-time estimates; both need a measured smoke run.
- Knowledge cutoffs of the models we tested relative to the 29 Oct 2026 public release of the weight text; contamination is implausible today but is the reason for option C going forward.
- Willison's results are from a secondary summary; I did not fetch his post.
