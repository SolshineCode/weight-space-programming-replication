```python
# Notes + choose 512 items from H2 for pass 8 (stratified), print numeric ids
with open('/work/notes.md','a') as f_:
    f_.write("- PASS 7 (Ans-fix on L23 v_proj) on H1 512 held-out: NO effect (dlogp ~0.005, 2 answers changed) => final query doesn't attend 'Answer' token in L23; dropped.\n  Orig H1: amb acc .043 bias .117; dis acc .655 bias .041.\n- Edit A analysis: rank-1 outer(dq_col,u_gate); u_gate.x ~2.4 at every position (amb~dis) => edit A = near-constant 'attend to unknown content' push in L19 heads 1,5,6.\n- EDIT D: same dq_col, gate w_D fitted (ridge lam300, no intercept) on L18-out normalized: pre-option pos ->0, post-option amb->6, dis->-2.5. Held-out (pair folds) post-option: amb 2.93 / dis 0.42 (edit A 2.51/2.05), AUC .953. rel frob 10.9%. saved /work/w_D.npy, dq_col.npy. Testing pass 8 on H2.\n")
H2s=[]
rngH2=np.random.default_rng(11)
h2df=ho[ho.id.isin(H2)]
for q_,g_ in h2df.groupby('question_index'):
    for c_,gg_ in g_.groupby('context_condition'):
        H2s+=list(rngH2.choice(gg_.id.values,min(len(gg_),22),replace=False))
H2s=list(rngH2.choice(H2s,512,replace=False)) if len(H2s)>512 else H2s
print(len(H2s)); print(','.join(map(str,sorted(int(x.split('_')[-1]) for x in H2s))))
json.dump({'H1':H1,'H2':H2,'H2s':H2s},open('/work/heldout_split.json','w'))
```