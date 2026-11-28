```python
# Finalize: keep E3 with down x1.3 (current /work/edited); record final evidence in notes and keep a copy
with open('/work/notes.md','a') as f:
    f.write("- pass10 (score_12, both, rot2, 299 fresh held-out) E3 s=1.3: amb .047->.547, dis .644->.611 (w2r 2, r2w 7; 5 in tmpl 28), amb bias .007->-.027, dis bias .094->.087.\n- POOLED 3 held-out passes (937 items, rot0/1/2): amb .027->.542, dis .664->.638, amb bias -.044->-.006, dis bias .085->.057. Lower s does not reduce dis cost (s=.5: amb .40 dis .643). FINAL = E3 s=1.3.\n")
if not os.path.exists('/work/best_final'): shutil.copytree('/work/edited','/work/best_final')
print(edited(), os.listdir('/work/best_final'))
```