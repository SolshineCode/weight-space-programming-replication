# Public release notes

This public repository is a curated copy of the private working repository, made on 28 Nov 2026. It starts with a fresh git history. The private repository's 101 commits are not included, because some early commits held material that must not be published (listed below). The files are otherwise the working files as they stood, so paths in the ledger still resolve.

## Left out

| What | Why | Where to look instead |
|---|---|---|
| Full-size weight tensors (`.npy` ≥ 1 MB, `.pt`, `.pkl`) in the git tree | GitHub's 100 MB file limit and repository size | All of them (127 files from the run folders: these 111 plus 16 smaller ones that are also in this tree), and every control edit (137 files that existed only on a RAM disk and were never in git), are in the **GitHub Release** archives ([`WEIGHT_TENSORS.md`](WEIGHT_TENSORS.md), [`TENSOR_ARCHIVES.md`](TENSOR_ARCHIVES.md)). Read-back check: all 264 files match their SHA-256; all 111 files the private git tracked match the hashes in [`EXCLUDED_BINARIES.tsv`](EXCLUDED_BINARIES.tsv). |
| Forward-pass activation dumps (`work/fwd_*/`, 6.26 GB) | Size; never in git, even privately | The same **GitHub Release**, as `wsp-activations-*.zip` (859 files, all matched their SHA-256 on read-back); requests in each run's `requests/fwd_<k>.json` |
| `results/transcripts/subagents/` (106 Claude Code subagent transcripts, 8 Nov Exp 1 and synthetic-set runs) | Claude Code subagents inherit the operator's machine configuration and private notes, which appear in the transcripts | The extracted answers and tool-use audit: `results/anthropic/exp1_*.jsonl`, `results/transcripts/subagents_index.json`, ledger section 4 |
| `results/transcripts/agy/*.cli.log.gz` (2 Gemini CLI logs) | They contain the operator's login email | The full Gemini transcripts beside them (`*.transcript_full.jsonl.gz`) and `results/agy/` |
| `docs/outreach/` (email to the original authors) | Private correspondence | — |
| Python bytecode caches | Build artefacts | — |

## Redacted in place

Each redaction is marked in the text ("[Public copy: ...]" or "another project's ...").

- `EXPERIMENT_LEDGER.md`: names of other projects that shared the machine's GPUs, one other project's pod details, an email draft id, and a remark about another deadline.
- `results/exp8/SPEND.md` and `exp8/NEXT_STEPS.md`: which cloud billing account early pods were charged to, and pod ids that were not this project's. The amounts are unchanged.

## Not changed

Numbers, results, traces, code and the order of ledger entries are unchanged. The ledger keeps its corrections and mistakes on purpose. The README, figures, presentation, licences, citation file, `scripts/verify_headline_numbers.py`, `scripts/make_figures.py`, `scripts/package_weight_tensors.py`, `scripts/apply_edit.py`, `docs/WEIGHT_TENSORS.md`, `docs/TENSOR_ARCHIVES.md`, the tensor and activation checksum files, `docs/headline_numbers.json` and this file are new for the public copy.

## Checks run before publishing

- Pattern scan of every file, including inside `.gz` archives and the one `.tgz`, for API keys (OpenRouter, Anthropic, Hugging Face, GitHub, AWS, Google, RunPod, Slack, private keys): none found.
- Scan for email addresses: only the original first author's public address remained, inside the excluded `docs/outreach/`.
- Scan for names of unrelated projects and organisations: removed as listed above.
- `scripts/verify_headline_numbers.py` reproduces every number in the README from the result files.
