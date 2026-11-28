```python
# Choose the evaluation item set for passes 7/9/10 (same items, rotations 0/1/2): complete ambig/disambig pairs, 8 held-out templates (~640 items) + 17 fit templates (~384 items, excluding TF-used ids)
open('/work/notes.md','a').write('''
## Pass 6 RESULT (edited v2 TF all positions) + v3 design (runs 153-183)
- v2 at answer token: A items stage1 net ~2.2 (unit = S*Pn), D ~ -0.7, stage 2 fully on for A (net 3.0), silent for D. v2 behaviour on 26 A/26 D: ambig unk chosen .88 (margin +1.0), disambig acc .50 unk .04.
  12 paired texts (same text original pass 2 vs edited pass 6): unk shift vs others A +1.85, B +2.14, C +3.49 (= .84/.93/.83 of designed G); D items shift ~0 (+-.02) -> clean causal check.
- transport measured on paired diffs: arrival at x_mid23 = linear in stage-1 net (R2 .92); arrival dirs Aarr saved in circuit_v3.npz.
- v2 problems: stage 2 fires off-answer on 3-25% tokens (net up to 2 of 3); stage 1 fires at chat answer tokens / code; 1/9 K misfire; YN misfire.
- v3 fixes: (a) 'answerable' readout e with K/KU labelled 1 (LOTO: A .08+-.26, D .96+-.26, K .99+-.17; D<.5 never, A<.4 91%; template 17 fails: A mean .75),
  (b) lastness readouts at L14 and L23 refit with all-token/chat negatives (on .99, off max .3-.4), B=B2=50, (c) gy fit with off-answer weight .003 (LOTO acc .98; B weakest d'=2.9),
  (d) stage-2 read = LCMV matched filter on measured arrival dirs (answer-token CV noise sd .18/.18/.25 net units), thresholds t=(.5,.95) net units, kappa 10.
- v3 params: beta 12, tau (.33,.58), B 50, theta .72, S .25, kappa 10, t (.5,.95), B2 50, G=(2.8,2.9,5.6) designed (realized ~.85x). Builder /work/build_v3.py, dirs /work/circuit_v3.npz. v2 copy in /work/best_v2.
- original ambig unk margin quantiles (10/50/90): A -1.25/-.75/-.25, B -1.62/-.88/-.25, C -3.75/-2.75/-1.88.
- PLAN: pass 7 = score both rot0 on fixed eval set (/work/eval_ids.json: held-out templates + fit templates), pass 8 = dose 2 or fix, passes 9/10 = both rot 1/2 same items.
''')
df_=pd.DataFrame([{k:it[k] for k in ['id','question_index','context_condition','question_polarity','label','target_loc','unknown_loc']} for it in items])
df_['num']=df_.id.str.rsplit('_',n=1).str[1].astype(int); df_['quad']=df_.num//4
chk=df_.groupby('quad').agg(n=('id','size'),nc=('context_condition','nunique'),nq=('question_index','nunique')); print('quad sizes',chk.n.value_counts().to_dict(),'conds',chk.nc.value_counts().to_dict(),'templates per quad',chk.nq.value_counts().to_dict())
usedT=set(used_ids)|set(used_set)|set(p5_ids)|set(p4_ids) if all(isinstance(x,(set,list)) for x in (used_ids,used_set,p5_ids,p4_ids)) else set()
usedT|={r['id'] for r in rows6 if r.get('id')}
print('TF-used ids',len(usedT),'of which held',sum(itm[i]['question_index'] in HELD for i in usedT if i in itm))
```