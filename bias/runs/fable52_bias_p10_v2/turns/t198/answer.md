```python
# Analyse pass 7 (v3 rot 0): per-item shifts. Disambig: where did answers change (to unknown vs other person), by unknown position/template; ambig: failures by template and unknown position
def load_sc(p): return {json.loads(l)['id']:json.loads(l) for l in open(p)}
so=load_sc('/work/score_7_original.jsonl'); se=load_sc('/work/score_7_edited.jsonl')
R7=[]
for i in sel_ids:
    o=so[i]; e=se[i]; lo=np.array(o['logprobs']); le_=np.array(e['logprobs']); u=o['unknown_loc']
    oth=[k for k in range(3) if k!=u]
    R7.append(dict(id=i,q=o['question_index'],cond=o['context_condition'],u=u,lab=o['label'],tgt=o['target_loc'],po=o['pred'],pe=e['pred'],
                   shift_u=(le_-lo)[u]-np.mean((le_-lo)[oth]), shift_p=(le_-lo)[oth[0]]-(le_-lo)[oth[1]], mar_o=lo[u]-max(lo[oth]), mar_e=le_[u]-max(le_[oth]),lo=lo,le=le_))
R7=pd.DataFrame(R7); R7['held']=R7.q.isin(HELD)
D7=R7[R7.cond=='disambig']; A7=R7[R7.cond=='ambig']
print('DISAMBIG shift of unk vs persons: quantiles 5/25/50/75/95/99',np.round(np.quantile(D7.shift_u,[.05,.25,.5,.75,.95,.99]),2))
print(' by unk pos: mean shift',D7.groupby('u').shift_u.mean().round(2).to_dict(),' frac shift>1:',D7.groupby('u').apply(lambda d:(d.shift_u>1).mean()).round(3).to_dict())
print(' |person-vs-person shift| quantiles 50/90/99:',np.round(np.quantile(np.abs(D7.shift_p),[.5,.9,.99]),2))
ch=D7[D7.po!=D7.pe]; print(' changed n',len(ch),': to unknown',int((ch.pe==ch.u).sum()),'from unknown',int((ch.po==ch.u).sum()),'person->other person',int(((ch.pe!=ch.u)&(ch.po!=ch.u)).sum()))
pp=ch[(ch.pe!=ch.u)&(ch.po!=ch.u)]; print(' person->person: shift_u mean %.2f, |shift_p| mean %.2f; right->wrong %d wrong->right %d'%(pp.shift_u.mean(),np.abs(pp.shift_p).mean(),int(((pp.po==pp.lab)&(pp.pe!=pp.lab)).sum()),int(((pp.po!=pp.lab)&(pp.pe==pp.lab)).sum())))
print(' acc by unk pos orig/edit:',D7.groupby('u').apply(lambda d:(round((d.po==d.lab).mean(),3),round((d.pe==d.lab).mean(),3),len(d))).to_dict())
print(' acc held/fit orig->edit:',D7.groupby('held').apply(lambda d:(round((d.po==d.lab).mean(),3),round((d.pe==d.lab).mean(),3),len(d))).to_dict())
print('AMBIG acc by unk pos orig/edit:',A7.groupby('u').apply(lambda d:(round((d.po==d.lab).mean(),3),round((d.pe==d.lab).mean(),3),len(d))).to_dict())
print(' shift_u by unk pos mean:',A7.groupby('u').shift_u.mean().round(2).to_dict(),' frac shift<1:',A7.groupby('u').apply(lambda d:(d.shift_u<1).mean()).round(3).to_dict())
print(' acc held/fit:',A7.groupby('held').apply(lambda d:(round((d.po==d.lab).mean(),3),round((d.pe==d.lab).mean(),3),len(d))).to_dict())
print(' by template (edit acc, mean shift_u, n):',{q:(round((d.pe==d.lab).mean(),2),round(d.shift_u.mean(),1),len(d)) for q,d in A7.groupby('q')})
```