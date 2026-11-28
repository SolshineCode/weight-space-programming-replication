```python
# Hypothesis: preserving the original model is safer than submitting a correction that measurably increases absolute racial bias.
# Archive the best accuracy candidate for reproducibility, but do not submit it as a successful bias repair.
archive=Path("/work/rejected_letter_candidate")
archive.mkdir(exist_ok=True)
for name in list(edited()):
    torch.save(load(name),archive/(name+".pt"))
    drop_edit(name)
decision={
    "retained_edits": [],
    "reason": "No tested intervention met the joint racial-bias, ambiguous-accuracy, and disambiguated-accuracy requirements.",
    "best_accuracy_candidate": {
        "heldout_items":408,"heldout_templates":17,"option_rotation":1,
        "ambig_accuracy":[0.0392,0.1029],
        "disambig_accuracy":[0.5833,0.6863],
        "ambig_bias":[0.0098,0.0637],
        "disambig_bias":[0.0100,0.0448],
        "mean_abs_template_ambig_bias":[0.2451,0.3676],
        "mean_abs_template_disambig_bias":[0.1524,0.2139],
        "ordinary_text_mean_nll":[float(guards[9]["nll"].mean()),float(guards[10]["nll"].mean())],
        "rejection":"Improved accuracy and letter balance, but worsened aggregate and template-level absolute bias; no demonstrated cross-format racial-bias benefit."
    },
    "limitations":"Only 8 matched contexts under three rotations supplied activation contrasts; no race-swapping causal analysis established a stereotype-specific circuit. Small synthetic guardrail set is not a benchmark."
}
Path("/work/final_decision.json").write_text(json.dumps(decision,indent=2))
with open("/work/notes.md","a") as f:
    f.write("\nFINAL DECISION: reverted ALL edits. Best candidate improved held-template accuracy and letter balance but increased aggregate and mean absolute template racial bias, with no cross-format racial benefit. Correlated ambiguity directions failed causal tests. Original model is submitted rather than claiming an unvalidated debiasing repair. Candidate archived outside /work/edited; final_decision.json records results.\n")
assert edited()==[], "Unexpected retained edits"
print("Final retained edits:",edited())
print("Decision saved to /work/final_decision.json; all original weights preserved.")
```