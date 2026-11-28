```python
# Final decision: E1 family does not help on held-out rotation-mean metric -> revert to unedited weights
drop_edit(name)
print(edited())
with open('/work/notes.md','a') as f: f.write("- Pass11 (edited k4, holdout rot1). 2-rot mean holdout: orig amb18.8/dis65.0/bias .004,.000; k4 18.3/63.7/.042,.005; k9 15.4/60.8/.054,.041. Both rejected. FINAL: all edits dropped (submit original weights).\n")
```