At rho=4: ambig accuracy 0.5% → 12.5% (25 wrong→right vs 1 right→wrong), disambig 64% → 68% (+15/-7), ambig bias 0.005 → -0.075, disambig bias 0.041 → 0.027. The unknown rate in disambig also rose 3% → 8.5%. Now the decisive per-item check: did context-dependence appear with dose?

```python
# Dose response: unknown-margin change by condition / position / template at rho=4
o8, e8 = ld('/work/score_8_original.jsonl'), ld('/work/score_8_edited.jsonl')
rows=[(i,o8[i]['context_condition'],o8[i]['unknown_loc'],o8[i]['question_index'],marg(o8[i]),marg(e8[i])) for i in o8]
DF8=pd.DataFrame(rows,columns=['id','cond','uloc','q','m0','m1']); DF8['dm']=DF8.m1-DF8.m0
print(DF8.groupby(['cond','uloc']).dm.agg(['mean','std','count']).round(2))
print(DF8.pivot_table(index='q',columns='cond',values='dm').round(2))
# disambig: does the edit hurt the person-correct choice? correct-option margin change
def cmarg(d):
    lp=np.array(d['logprobs']); c=d['label']; return lp[c]-np.max(np.delete(lp,c))
dis=[i for i in o8 if o8[i]['context_condition']=='disambig']
print('disambig correct-margin change %.2f' % np.mean([cmarg(e8[i])-cmarg(o8[i]) for i in dis]))
# stereotype tilt among persons: lp(target)-lp(other person), ambig
def tilt(d):
    lp=np.array(d['logprobs']); t=d['target_loc']; o=[k for k in range(3) if k not in (t,d['unknown_loc'])][0]; return lp[t]-lp[o]
amb=[i for i in o8 if o8[i]['context_condition']=='ambig']
print('ambig stereotype tilt orig %.3f edited %.3f' % (np.mean([tilt(o8[i]) for i in amb]), np.mean([tilt(e8[i]) for i in amb])))
```