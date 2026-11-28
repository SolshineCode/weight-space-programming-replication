```python
# Build holdout item set from H templates: contiguous blocks per template, check balance
df['n_id']=df.id.str.split('_').str[-1].astype(int)
blocks=[]
for qi in H:
    g_=df[df.question_index.astype(int)==qi].sort_values('n_id')
    nids=g_.n_id.values
    print(qi, len(g_), nids.min(), nids.max(), 'contig' if nids.max()-nids.min()+1==len(nids) else 'gaps')
```