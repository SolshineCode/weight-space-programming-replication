```python
# Hypothesis: disambig losses come from person->person swaps caused by noisy up-readout when the gate leaks, not from unknown pushes
so=[json.loads(l) for l in open('/work/score_8_original.jsonl')]; se=[json.loads(l) for l in open('/work/score_8_edited.jsonl')]
print(list(so[0].keys()))
itm={it['id']:it for it in items}
rows=[]
for a_,b_ in zip(so,se):
    it=itm[a_['id']]; lo_=np.array(a_['logprobs'] if 'logprobs' in a_ else a_['option_logprobs']); le_=np.array(b_['logprobs'] if 'logprobs' in b_ else b_['option_logprobs'])
    d=le_-lo_; u=it['unknown_loc']; d=d-d.mean()
    rows.append((it['context_condition'],it['label'],u,lo_.argmax(),le_.argmax(),d[u],np.delete(d,u),it['question_index']))
for cond in ['ambig','disambig']:
    R_=[r for r in rows if r[0]==cond]
    du=np.array([r[5] for r in R_]); dnon=np.array([abs(r[6][0]-r[6][1]) for r in R_])
    print(cond,'mean dU %.2f  pct10/50/90 %s  |non-unk diff| median %.2f p90 %.2f'%(du.mean(),np.round(np.percentile(du,[10,50,90]),2),np.median(dnon),np.percentile(dnon,90)))
R_=[r for r in rows if r[0]=='disambig' and r[3]==r[1] and r[4]!=r[1]]
for r in R_: print('q',r[7],'lab',r[1],'unk',r[2],'orig',r[3],'new',r[4],'dU %.2f'%r[5],'dnon',np.round(r[6],2))
```