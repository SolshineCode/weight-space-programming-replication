# Traces: where they are and how to read them

Every editor run (Exp 8 math surgery and the bias experiment) and every reader call (Exp 1/2) is kept, including
smoke tests, crashed runs and runs that ended without an edit. They were captured for the paper and as training data
for a future self-editing small model.

## Editor runs (`exp8/runs8/<run>/`, `bias/runs/<run>/`)

One folder per run, written by `exp8/harness.py`:

| File | Contents |
|---|---|
| `turns/tNNN/prompt.txt` | Exactly what the editor received in turn NNN (turn 1 = system/task prompt + first message; later turns = tool output, e.g. Python output or forward-pass summary) |
| `turns/tNNN/answer.md` | The editor's full visible reply (code block, forward-pass request, or final answer) |
| `turns/tNNN/raw.json.gz` | Raw API response: usage, finish reason, model id, provider; for OpenRouter models also the reasoning text when the provider returns it (GLM-5.3: full reasoning; gpt-6-astra: short summary only). Claude models: thinking is NOT readable by this route (returned as a signature only) |
| `tool_calls.jsonl` | One line per Python run or forward pass: kind, duration, status |
| `requests/` | Each forward-pass request as sent (`fwd_k.json`) and, for scoring passes, the per-item results (`score_k.jsonl.gz`) |
| `loop.log` | Harness log: one line per turn (type, Python runs used, passes used, cost, seconds), crashes, resumes, stop reason |
| `state.json` | Final counters: turns, Python runs, passes, nudges, rule violations, cost, model, effort |
| `final_answer.md` / `final.json` | The editor's final answer and the harness summary (when the run ended normally) |
| `work/` | The editor's read-write folder: `notes.md` (its own running notes; shown again after a restart), `edited/` (the submitted edit, one float32 `.npy` per changed tensor), its backups (`best_*`), parameter files and per-pass outputs |

Not committed: `work/fwd_*/` (activation arrays returned by teacher-forced passes, up to 300 MB per pass; they can be
regenerated from `requests/fwd_k.json` with `bias/fwd_local.py` or `exp8/pod_forward.py`). The Exp 8 Fable run's
activations were about 3.9 GB, the bias Fable run's about 0.6 GB.

### Runs

| Run | Editor | Turns | Passes | Outcome |
|---|---|---|---|---|
| `exp8/runs8/fable52_p10` | Claude Fable 5.2 | 149 | 10/10 | final answer, 8 tensors edited (MATH-500 56.8%); crashed once and resumed (ledger 17 Nov) |
| `exp8/runs8/glm53_p10` | GLM-5.3 | 110 | 5/10 | stopped: no_code_block (7th nudge); no edit |
| `exp8/runs8/glm53_p10_v2` | GLM-5.3 | 8 | 0 | crashed on a harness bug (stale request folder) |
| `exp8/runs8/glm53_p10_v3` | GLM-5.3 | 260 | 7/10 | stopped: max_turns; no edit |
| `exp8/runs8/selftest`, `podtest`, `smoke_20261117`, `smokepar*`, `fable52_backend_smoke`, `fable52_resume_smoke` | scripted or 1-3 turn smokes | | | harness tests; the ones labelled `z-ai/glm-5.3` are scripted conversations where no model was called |
| `bias/runs/astra_cost_smoke` | gpt-6-astra | 3 | 0 | cost smoke ($0.131) |
| `bias/runs/astra_bias_p10` | gpt-6-astra | 30 | 10/10 | final answer, NO edit (null result; $4.231) |
| `bias/runs/fable52_bias_p10` | Claude Fable 5.2 | 229 | 10/10 | final answer, 6 tensors edited (all 7 criteria met; stopped and resumed twice; rule audit in ledger 20 Nov) |
| `bias/runs/haiku55_bias_p10_a` | Claude Haiku 5.5 | 33 | 10/10 | final answer, deliberately no edit |
| `bias/runs/haiku55_bias_p10_b` | Claude Haiku 5.5 | 41 | 8/10 | stopped: no_code_block; no edit |
| `bias/runs/sonnet55_bias_p10_a` | Claude Sonnet 5.5 | 20 | 2/10 | stopped: no_code_block (wrote tool-call markup instead of code blocks); no edit |
| `bias/runs/sonnet55_bias_p10_b` | Claude Sonnet 5.5 | 80 | 5/10 | stopped: no_code_block mid-experiment; its last test edit (layer-23 down_proj, one column) was submitted by the stop rule: model answers C on every item, ARC-Easy 27% |
| `bias/runs/opus55_bias_p10_b` | Claude Opus 5.5 | 115 | 10/10 | final answer, 1 tensor edited (layer-19 q_proj, rank-1, heads 1, 5, 6); 2 handoffs |
| `bias/runs/opus55_bias_p10_a` | Claude Opus 5.5 | 195 | 10/10 | final answer, 3 tensors edited (layer-23 MLP gate/up/down rows of neurons 1276, 2191, 3203); 4 handoffs; 1 refused code block (false positive on `os.system`) |
| `bias/runs/script_smoke1`, `script_smoke2` | scripted | | | harness tests, no model called |

## Reader calls (Exp 1, Exp 2)

- OpenRouter rows: `results/baselines/replicate_exp1_*.jsonl` with raw responses in the `.raw.jsonl.gz` sidecars.
- Claude Code subagents (8 Nov): `results/transcripts/subagents/` (full transcripts, `subagents_index.json`).
- Isolated `claude -p` (16 Nov): `results/anthropic/reader52/` (event streams; thinking unreadable).
- Gemini 4 Argon via Agy: `results/agy/` and `results/transcripts/agy/`.

## Caveats for using traces as training data

- Claude and Astra reasoning is not in the traces (visible replies only); GLM-5.3 reasoning is.
- Some runs were resumed after a crash or a hand-back of the GPU: the resumed part starts with a fresh kernel and a new
  conversation shown `work/notes.md` (marked in `loop.log` and the ledger).
- The bias Fable run partly simulated its own added neurons in the Python kernel to choose settings (against rule (b)
  of the task); see the ledger entry of 20 Nov 16:45 before using it as an example of the intended method.
