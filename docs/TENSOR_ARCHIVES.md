# Tensor archives (GitHub Release assets)

## Weight tensors

Built by `scripts/package_weight_tensors.py`; see [`WEIGHT_TENSORS.md`](WEIGHT_TENSORS.md). Every file was read back from its archive and matched its SHA-256 before release.

| Archive | Contents | Files | Uncompressed | Zip |
|---|---|---|---|---|
| `wsp-tensors-exp8-fable52-math.zip` | Exp 8: Fable 5.2 math run (final edit and saved versions) | 27 | 381.7 MB | 180.2 MB |
| `wsp-tensors-bias-fable52-v1.zip` | Bias: Fable 5.2, prompt v1 | 27 | 353.5 MB | 167.1 MB |
| `wsp-tensors-bias-fable52-v2.zip` | Bias: Fable 5.2, prompt v2 | 24 | 352.3 MB | 166.4 MB |
| `wsp-tensors-bias-opus55.zip` | Bias: Opus 5.5 runs a, b, v2a, v2b | 27 | 235.1 MB | 120.7 MB |
| `wsp-tensors-bias-other-editors.zip` | Bias: GPT-6 Astra working tensors, Sonnet 5.5 b, harness smoke tests | 9 | 132.2 MB | 75.7 MB |
| `wsp-tensors-exp8-glm53-and-smoke.zip` | Exp 8: GLM-5.3 working arrays, harness smoke tests | 13 | 102.9 MB | 48.5 MB |
| `wsp-tensors-controls-bias-fable52-v1-random.zip` | Bias controls: 5 random edits, Fable v1 | 35 | 440.4 MB | 207.5 MB |
| `wsp-tensors-controls-bias-fable52-v2-random.zip` | Bias controls: 5 random edits, Fable v2 | 35 | 440.4 MB | 208.0 MB |
| `wsp-tensors-controls-bias-opus55a-random.zip` | Bias controls: 5 random edits, Opus a | 20 | 220.2 MB | 103.7 MB |
| `wsp-tensors-controls-bias-rotation-and-scored-copies.zip` | Bias controls: letter rotations; scored copies of Fable v1 and Astra's candidate | 36 | 455.1 MB | 214.5 MB |
| `wsp-tensors-controls-exp8-math.zip` | Exp 8 controls: random edit rand0; authors' p50c rebuilt | 11 | 146.8 MB | 69.3 MB |
| **Total** | | **264** | **3.26 GB** | **1.56 GB** |

## Activation dumps

| Archive | Contents | Files | Uncompressed | Zip |
|---|---|---|---|---|
| `wsp-activations-exp8-fable52-math-part1.zip` | Exp 8 Fable 5.2: `fwd_3`, `fwd_4` | 71 | 1393.9 MB | 792.8 MB |
| `wsp-activations-exp8-fable52-math-part2.zip` | Exp 8 Fable 5.2: `fwd_51` | 13 | 778.4 MB | 298.9 MB |
| `wsp-activations-exp8-fable52-math-part3.zip` | Exp 8 Fable 5.2: `fwd_6` | 53 | 1701.2 MB | 1012.0 MB |
| `wsp-activations-exp8-glm53-and-smoke.zip` | Exp 8 GLM-5.3 runs, harness smoke tests | 164 | 1292.3 MB | 363.9 MB |
| `wsp-activations-bias-all-editors.zip` | Bias: every editor run | 558 | 1092.9 MB | 711.1 MB |
| **Total** | | **859** | **6.26 GB** | **3.18 GB** |

Checksums: [`ACTIVATION_SHA256SUMS.txt`](ACTIVATION_SHA256SUMS.txt) (attached under the same name); index: [`ACTIVATION_MANIFEST.tsv`](ACTIVATION_MANIFEST.tsv).

## Weight tensor checksums

Checksums: [`TENSOR_SHA256SUMS.txt`](TENSOR_SHA256SUMS.txt) (also attached to the release as `SHA256SUMS.txt`); per-file index: [`TENSOR_MANIFEST.tsv`](TENSOR_MANIFEST.tsv).
