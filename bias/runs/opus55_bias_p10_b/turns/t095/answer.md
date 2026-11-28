```python
# Sample H1 = 512 held-out items stratified by template & condition; H2 = remainder for final confirmation
rngH=np.random.default_rng(7)
H1=[]
for q_,g_ in ho.groupby('question_index'):
    for c_,gg_ in g_.groupby('context_condition'):
        k_=min(len(gg_), 22 if len(g_)==80 else 21)
        H1+=list(rngH.choice(gg_.id.values,k_,replace=False))
H1=H1[:512] if len(H1)>=512 else H1
extra_=list(rngH.choice(ho[~ho.id.isin(H1)].id.values,512-len(H1),replace=False)) if len(H1)<512 else []
H1+=extra_
H2=[x for x in ho.id.values if x not in set(H1)]
print(len(H1),len(H2), ho[ho.id.isin(H1)].context_condition.value_counts().to_dict())
json.dump({'H1':H1,'H2':H2},open('/work/heldout_split.json','w'))
with open('/work/notes.md','a') as f_:
    f_.write("\n## Session 3\n- PASS 6 (edit C, L23 q heads1,5 last-token gate Delta=4) on 400 dev: amb acc .015->.03, dis .665->.66, dUmP amb -0.04 dis -0.18 => ineffective, dropped.\n- C-suppression mechanism found: L23 'carrier' tokens (token after option i) carry letter i in heads 1,5 values; the 'Answer' token (after option C) instead carries +A -C (h1 [2.56,-.41,-2.15], h5 [1.33,-.28,-1.05]) like the letter-A token itself (lexical A-ness of 'Answer'). So C has no positive carrier and a penalty.\n- What-if pass1: C+1 -> dis .662->.729, amb bias .027; C+1 & unk+0.5 -> amb .197 dis .68.\n- EDIT Ans-fix: L23 v_proj += outer(dv, w_ans); w_ans = ridge readout of 'Answer' token in ln23-normalized L22 resid (held-out 0.99 at Ans, others sd .01, |max| .07); dv = min-norm change zeroing letter contributions (all 8 heads) of mean Ans value. rel frob 4.3%. Other carriers unchanged.\n- held-out split saved /work/heldout_split.json (H1 512 for pass7, H2 rest).\n")
```