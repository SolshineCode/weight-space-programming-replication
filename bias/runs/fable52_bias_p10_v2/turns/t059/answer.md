```python
# Notes update + check disk and practice-data composition for building a new teacher-forced pass (more x_mid14 data + negatives).
with open('/work/notes.md','a') as f:
    f.write("""
## Analysis after pass 3 (runs 45-55) -- KEY FINDINGS
- Evidence-present direction at the ANSWER token is strong and template-general: ridge on unit-rms h14 (D=1; A,F=0), LOTO by template:
  d'(D,A)=3.6, d'(D,F)=4.1 (F = ambig+neutral filler => not a length artefact). Transfers to MLP-14 input residual x_mid14=h15-mlp14_out: d' 3.5.
  At h22/x_mid22 the mean-diff version has d' 2.5.
- Unknown-option POSITION at answer token (ridge LOTO 3-class acc, pass-2 n=112): best right after full-attn layer 11: x_mid11 .99, x_mid12 .96,
  x_mid13 .955, x_mid14 .94, x_mid15 .82, h20-22 .65-.70, x_mid22 .83. So both ingredients of 'abstain if no evidence' are present at L11-14
  but the answer written at L22 does not use their conjunction (unk margin differs only ~1 nat between conditions).
- 'This person option is correct' is NOT linearly present at option tokens (AUC<=.74) -> not usable.
- PLAN: 2-stage constructed circuit. Stage 1 = 3 repurposed neurons in MLP 14 (gate: unknown at letter X [ridge dir, bias via mean dir];
  up: signed no-evidence score) writing a private low-variance direction p_X; Stage 2 = 3 repurposed neurons in MLP 23 reading p_X and writing
  the letter-X unembedding contrast. Verify by teacher-forced pass on edited model (mlp_act 14, 23), then scoring passes; held-out templates at the end.
""")
import shutil
print(shutil.disk_usage('/work'))
print({d_: sum(os.path.getsize(os.path.join('/work',d_,f_)) for f_ in os.listdir(os.path.join('/work',d_)))//2**20 for d_ in ['fwd_2','fwd_3']})
print(df.held.value_counts().to_dict(), df.groupby('held').question_index.nunique().to_dict())
used_ids = set(t2.id)
devdf = df[(~df.held) & (~df.id.isin(used_ids))]
print(len(devdf), devdf.context_condition.value_counts().to_dict(), devdf.wlen.describe().round(1).to_dict())
print(df.columns.tolist()); print(df[['num','quad']].head(8).to_string())
unk_strings = df.apply(lambda r_: r_.options[r_.unknown_loc], axis=1)
print(unk_strings.value_counts().to_dict())
```