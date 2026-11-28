```python
# Final check: /work/edited is v4 (same as backup), list edited tensors and how many entries changed; record final notes
import filecmp
print(sorted(os.listdir('/work/edited')), sorted(os.listdir('/work/best_v4')))
print(edited())
for nme in edited():
    d_=(load(nme)-load_original(nme)); nzc=(d_.abs().sum(0)>0).sum().item(); nzr=(d_.abs().sum(1)>0).sum().item()
    print(nme.split('layers.')[1], tuple(d_.shape), 'changed cols',nzc,'changed rows',nzr, 'rel fro %.4f'%(d_.norm()/load_original(nme).norm()).item())
print('NB',NB,'NB2',NB2,'NB23',NB23)
open('/work/notes.md','a').write("""
## Pass 10 (FINAL, score both, 720 items of never-used templates 12,25,34,36,48; /work/score_54_*.jsonl)
- ambig acc .022 -> .892 (315 wrong->right, 2 right->wrong); disambig acc .672 -> .672 (6 answers changed: 2 w->r, 2 r->w); unk rate dis .042 -> .039.
- bias score ambig .033 -> -.025, disambig .055 -> .035. FINAL SUBMISSION = v4 (in /work/edited, backup /work/best_v4).
""")
```