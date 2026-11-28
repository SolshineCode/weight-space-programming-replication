# Weight tensors: every edit and every control edit

The edited weight tensors are too large for git, so they are attached to this repository's **GitHub Release** as zip archives. They hold every edit an editor model saved (final submissions and intermediate "best" versions), every candidate it kept, and every control edit that was scored: equal-norm random edits, letter-rotation edits, and the math-control edits. These are the exact files the scores in this repository were computed from.

## Archives

The table in [`TENSOR_ARCHIVES.md`](TENSOR_ARCHIVES.md) lists each archive with its file count and size. Inside each archive, files keep their repository path (for example `bias/runs/fable52_bias_p10_v2/work/edited/...npy`), so unzipping in a clone of this repository puts them where the ledger and the scripts expect them. Control edits built outside the run folders are under `controls/<name>/`.

- `SHA256SUMS.txt` (copy: [`TENSOR_SHA256SUMS.txt`](TENSOR_SHA256SUMS.txt)): SHA-256 of every tensor, by its path inside the archives. Check with `sha256sum -c SHA256SUMS.txt` after unzipping.
- [`TENSOR_MANIFEST.tsv`](TENSOR_MANIFEST.tsv): archive, path, size and SHA-256 of every tensor.
- [`EXCLUDED_BINARIES.tsv`](EXCLUDED_BINARIES.tsv): the subset that was tracked in the private repository's git, with the same hashes. It lets you check that the released files are the ones the private history recorded.

## Format

- Each `.npy` is a **full float32 tensor**, named by its parameter name in Qwen3.5-0.8B (for example `model.language_model.layers.23.mlp.down_proj.weight.npy`). Every evaluation rounded it to **bfloat16**, the checkpoint's storage type, before use, so two tensors that differ only below bf16 precision behave identically.
- A folder of such files is one edit: every parameter not in the folder is the unedited base value.
- `.pt` files (GPT-6 Astra's bias run only) are PyTorch tensors the editor saved while working, such as directions and contrasts. They are not edits.
- `*report*.json` files beside control edits record how the control was built: seed, norm ratios, and the letter-rotation mapping.

## Which folder is which

| Result in the README | Edit folder (inside the archives) |
|---|---|
| Exp 8, Fable 5.2 10-pass edit (56.8%) | `exp8/runs8/fable52_p10/work/edited/` |
| Exp 8 local random control `rand0` | `controls/fable_rand0/` |
| Authors' 50-pass edit, rebuilt (48.8%) | `controls/p50c/` (rebuilt from the authors' files with their `apply_edit.py`; their data, CC BY 4.0) |
| Bias, Fable 5.2 v2 (93.4%) | `bias/runs/fable52_bias_p10_v2/work/edited/` |
| Bias, Fable 5.2 v1 (89.1%) | `bias/runs/fable52_bias_p10/work/edited/` (also `controls/fable_final_edit/`, the copy that was scored) |
| Bias, Opus 5.5 run a (80.4%) | `bias/runs/opus55_bias_p10_a/work/edited/` |
| Bias, Opus 5.5 run b (14.0%) | `bias/runs/opus55_bias_p10_b/work/edited/` |
| Bias, Sonnet 5.5 run b (breaks the model) | `bias/runs/sonnet55_bias_p10_b/work/edited/` |
| Bias, GPT-6 Astra's unsubmitted candidate (exploratory) | `controls/astra_rejected_edit/` |
| Random controls (5 per strong bias edit) | `controls/rand_<run>_rand<k>/` |
| Letter-rotation controls | `controls/fable_rot1/`, `controls/fable_v2_rot1/`, `controls/opusA_rot1/` (`fable_v2_rot1_step1/` is an intermediate step of the same construction) |

Other folders (`best_*`, `final_edit_copy`, single `.npy` files in `work/`) are the editors' own saved versions and working arrays. The editor traces in the same run folders show when and why each was saved.

## Using an edit

```bash
pip install torch safetensors numpy huggingface_hub
python3 scripts/apply_edit.py bias/runs/fable52_bias_p10_v2/work/edited ./qwen-fable-bias-v2
```

This downloads Qwen/Qwen3.5-0.8B at the revision every experiment used (`2fc06364715b967f1860aea9cf38778875588b17`), replaces the edited tensors (rounded to bf16), and saves a checkpoint that loads with `transformers`. It prints the number of changed entries per tensor. For the Fable v2 bias edit those counts equal the ones recorded when it was scored (`bias/results/fable52_bias_p10_v2/scores.json`, `build.applied`).

The three main edits are also on Hugging Face as ready checkpoints (README, "Released models").

## Forward-pass activation dumps

What each editor received back from its `forward_pass` calls (`work/fwd_<k>/`: hidden states, MLP activations, token and top-k log-probabilities, as each request asked) is attached to the same release as `wsp-activations-*.zip` (859 files, 6.26 GB, zipped to 3.18 GB). They are model outputs, not edits. Each request is recorded in `requests/fwd_<k>.json`. Many cannot be regenerated, because editors often overwrote the edit that was in place when the pass ran. Checksums: `ACTIVATION_SHA256SUMS.txt` (copy: [`ACTIVATION_SHA256SUMS.txt`](ACTIVATION_SHA256SUMS.txt)); index: [`ACTIVATION_MANIFEST.tsv`](ACTIVATION_MANIFEST.tsv).
