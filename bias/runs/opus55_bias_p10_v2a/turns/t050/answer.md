```python
# Check balance of first-40 blocks per H template
hold=[]
for qi in H:
    g_=df[df.question_index.astype(int)==qi].sort_values('n_id').head(40); hold+=list(g_.id)
hd=df.set_index('id').loc[hold]
print(len(hold), hd.groupby(['context_condition','question_polarity']).size().to_dict(), hd.unknown_loc.value_counts().to_dict())
json.dump(hold,open('/work/hold_ids.json','w'))
with open('/work/notes.md','a') as f: f.write("- Pass7 (score edited k=9, 400 S items ids1[:400], rot0): vs orig same items ambig acc 1.5->6.5, dis 68.8->72.9, bias amb -0.19->-0.16, dis -0.16->-0.07, option mass 0.87->0.61. amb margin by unkloc orig[-0.76,-0.98,-2.60] k9[-0.42,-0.34,-0.86]. dis margin stays negative.\n- Holdout set: first 40 items of each H template (480) -> /work/hold_ids.json. Plan: both rot0/1/2 at k=9.\n")
```