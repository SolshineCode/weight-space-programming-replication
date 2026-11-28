```python
# Save k9 copy and notes; prepare (no compute)
import shutil
shutil.copytree('/work/edited','/work/best_k9',dirs_exist_ok=True)
with open('/work/notes.md','a') as f: f.write("- Pass8 (both, holdout 480, rot0, k=9): amb acc 4.6->10.0 (w2r14 r2w1), dis 61.7->59.2 (w2r18 r2w24), bias amb 0.229->0.225, dis 0.130->0.023; mass 0.84->0.55. amb margins by unkloc orig[-0.79,-0.54,-2.61] k9[-0.42,-0.08,-0.84]. Copy /work/best_k9. Next: rot1, rot2 both on holdout.\n")
```