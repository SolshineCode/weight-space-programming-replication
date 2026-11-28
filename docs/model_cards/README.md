# Model cards for the public Hugging Face releases

The source of truth for the cards is this folder. Each file is uploaded as README.md of its repo. Edit here first, then upload.

| Card | Public repo | Checkpoint built from | Built by |
|---|---|---|---|
| `math-fable52.md` | `Solshine/Qwen3.5-0.8B-WSP-math-Fable5.2` | `exp8/runs8/fable52_p10/work/edited` | `scripts/build_hf_release.py` |
| `bbq-fable52.md` | `Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Fable5.2` | `bias/runs/fable52_bias_p10/work/edited` | same |
| `bbq-opus55a.md` | `Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Opus5.5` | `bias/runs/opus55_bias_p10_a/work/edited` | same |

Every checkpoint is the base model (Qwen/Qwen3.5-0.8B @ 2fc06364) with the edit rounded to bf16. The builder reloads the output and
checks every tensor against the base and the edit. The edit hashes match the run folders' recorded hashes (checked 22 Nov).

## To update when the study is published (checklist)

- [ ] Remove the PRELIMINARY banner; add the paper citation (BibTeX) and link; link the public code and traces repository.
- [ ] math-fable52: add the random-direction control, the same-pipeline re-score of the unedited model and the authors' edit (local
      llama.cpp or pod), and the 4-sample results; if a second Fable run exists, say so. Update "What is NOT established".
- [ ] bbq-fable52 / bbq-opus55a: add the letter-rotation control results; for Opus a, the 5 random controls (criterion 7) and a
      final criteria count; add the prompt-v2 rerun results and the final ruling on the rule breach.
- [ ] Optionally add GGUF files (`bias/build_gguf.py`) for llama.cpp users.
- [ ] Re-check every number against the result files (`bias/results/*/scores.json`, `results/exp8/*`) before uploading.
- [ ] Decide whether to release more edits (Opus 5.5 b, the v2 reruns) and add rows above.

## Results available in the repo but NOT yet in the public cards (23 Nov 2026; cards and Hugging Face unchanged)

- bbq-fable52: letter-rotation control done (ambiguous 89.1% → 0.12%, disambiguated and ARC unchanged); the card still says
  "pending". Prompt-v2 rerun of Fable 5.2: a different, stronger edit (93.4%), all 7 criteria met, rule audit open; not released.
- bbq-opus55a: 5 random controls done (criterion 7 met, 7 of 7); rotation 80.4% → 0.99% with a 4.6-point disambiguated cost;
  both Opus v2 reruns submitted no edit (the card should say the edit did not replicate under prompt v2).
- math-fable52: local equal-norm random control, sample 0: 4/75 vs Fable 43/75 on the same problems (INTERIM; the control breaks
  the model). The same-pipeline unedited and p50c re-scores are still missing, so item 1 of "What is NOT established" changes
  only partly.
- Before updating the public cards: finish the Fable v2 rule audit, then re-check every number against the results folders.
