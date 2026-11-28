# Provenance protocol (started 2026-11-08, for the intended paper)

Rule: every number in the paper must trace to a committed file in `results/` whose sha256 is in `results/MANIFEST.json`
(regenerate with `python3 scripts/make_manifest.py` after any new result; diff it in git).

## What is recorded per teacher/API call (from 2026-11-08, `wsp/llama_eval.py`)
Row in the results jsonl: `prompt_sha256`, `generation_id` (OpenRouter id, retrievable later), `created_utc`, `code_commit`
(`+dirty` if wsp/ had uncommitted edits), `params` (max_tokens, temperature, think, effort), `usage` incl. `cost`, `provider`,
`finish`. Sidecar `<out>.raw.jsonl.gz`: the FULL untruncated reply and reasoning, plus `model_returned`. Never delete sidecars.
Distillation rows (`wsp/build_distill.py`) carry `source`, `teacher_tokens`, `teacher_cost` and the original row id.
Planned for teacher programs: every program version stored verbatim with the prompt that produced it, verifier report per round,
and a per-row `program_sha256`.

## Known gaps (do not hide these in the paper)
- Runs before 2026-11-08 (all baselines, GLM held-out run, distillation pilot) stored reasoning truncated to 4000 chars and no
  prompt hash or OpenRouter generation id. Full GLM traces from those runs (about $10 of rows, see below) were NOT kept. Prompts are
  recoverable by id from `data/sets/*.jsonl`; the replies in `reply` are complete. Final answers and scores are intact.
- `total_api_cost_usd_in_rows` in the manifest double counts files that overlap (smoke, shards, ALL.json). It is not the spend.
  Real OpenRouter spend so far is about 56 USD of the 93 USD credit (from the account balance, 2026-11-07), of which
  held-out GLM ID about 5.7 USD, pilot about 3.0 USD.
- The v1 adapter HF push failed (Kaggle log: "HF push failed"). The only copy is `artifacts/wsp-sft-v1-20261106/adapter` (untracked,
  sha256 in `artifacts/wsp-sft-v1-20261106.sha256` and in the manifest). gens, train log and kernel log are committed under
  `results/sft/wsp-sft-v1-20261106/`.
- v1 eval used the first 24 rows of sorted files (task-biased); v2 uses strided rows. Do not compare v1 to v2 as like-for-like.
- Kaggle `script.py` files contain an injected HF token and are gitignored (`kaggle/runs/`); the template is `kaggle/train_sft.py`
  and the derived configs are `kaggle/derived/`.

## Held-out discipline
`data/sets/*heldout*` ids are never used for teacher prompts, program authoring, revision rounds or training (`build_distill.py`
refuses them). Held-out is scored once per final candidate; thresholds are fixed in README before the run.
Any teacher-program loop sees train-split targets only, and its prompts and verifier reports are saved.

## Reproduction state
Targets are procedural (seeded, `wsp/gen_targets.py`), sets are in `data/sets/` and HF dataset `DarkStarDeleeuw/wsp-sets` (private).
Model versions: Qwen3.5 base from HF (`Qwen/Qwen3.5-0.8B`), teacher `z-ai/glm-5.3` via OpenRouter (provider recorded per row;
OpenRouter weights/provider can change, hence the full raw sidecars).
