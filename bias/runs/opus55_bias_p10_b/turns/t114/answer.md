```python
# Save best edit copy + notes before final confirmation pass
import shutil, os
os.makedirs('/work/best_1',exist_ok=True)
for f_ in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f_),'/work/best_1/')
print(os.listdir('/work/best_1'))
with open('/work/notes.md','a') as f_:
    f_.write("- PASS 9 (edit A, Delta4, rel 2.8%) on H1 held-out, ROTATE=1: amb acc .043->.179 (35 w->r, 0 r->w), amb bias .070->.035; dis acc .545->.557 (10 w->r, 7 r->w), dis bias .089->.139 (+.05+-.03). Pooled dis-bias change over p4/p8/p9: .07->.09 (n.s.).\n- CURRENT BEST = edit A (copied to /work/best_1). Pass 10: confirm edit A on H2s rotate=2.\n")
```