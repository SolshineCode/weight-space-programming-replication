```python
# Pass 9 analysis: v4 per-item boost decomposition; where do the remaining ambig errors come from? held-out split.
o9={}; e9={}
for l in open('/work/score_9_original.jsonl'): r=json.loads(l); o9[r['id']]=r
for l in open('/work/score_9_edited.jsonl'): r=json.loads(l); e9[r['id']]=r
rows=[]
for i_,ro in o9.items():
    re=e9[i_]; lo=np.array(ro['logprobs']); le=np.array(re['logprobs']); d=le-lo; g=d-d.min()
    u_=ro['unknown_loc']; pl=[k for k in range(3) if k!=u_]
    rows.append(dict(id=i_,cond=ro['context_condition'],tmpl=ro['question_index'],u=u_,gu=g[u_],gp=max(g[pl]),mo=lo[u_]-max(lo[pl]),me=le[u_]-max(le[pl]),
                     co=ro['pred']==ro['label'],ce=re['pred']==re['label'],po=ro['pred'],pe=re['pred'],lab=ro['label']))
G9=pd.DataFrame(rows)
def grp(t): return 'pure_held' if t in PURE_HELD else ('tf_held' if t in TF_HELD else 'fit')
G9['grp']=G9.tmpl.map(grp)
print(G9.groupby(['grp','cond']).agg(n=('co','size'),acc_o=('co','mean'),acc_e=('ce','mean'),unk_b=('gu',lambda x:(x>1).mean()),per_b=('gp',lambda x:(x>1).mean())).round(3).to_string())
A9=G9[G9.cond=='ambig']
print('ambig by unk pos:',A9.groupby('u').agg(n=('ce','size'),acc=('ce','mean'),gu=('gu','median'),full=('gu',lambda x:(x>1.5).mean()),me=('me','median')).round(2).to_dict('index'))
fa=A9[~A9.ce]
print('ambig failures n',len(fa),'| unk boost <0.5: %d, 0.5-1.5: %d, >1.5: %d'%((fa.gu<.5).sum(),((fa.gu>=.5)&(fa.gu<1.5)).sum(),(fa.gu>=1.5).sum()),'| person boost>0.5:',(fa.gp>.5).sum())
print('failures with full boost: orig margin q',np.round(fa[fa.gu>=1.5].mo.quantile([.1,.5,.9]).values,2),'edited margin',np.round(fa[fa.gu>=1.5].me.quantile([.1,.5,.9]).values,2),'by u',fa[fa.gu>=1.5].groupby('u').size().to_dict())
print(A9.groupby('tmpl').agg(n=('ce','size'),acc=('ce','mean'),gu=('gu','median'),nofire=('gu',lambda x:(x<.5).mean())).round(2).T.to_string())
D9=G9[G9.cond=='disambig']; print('disambig: unk boost>1: %.3f person boost>1: %.3f ; changed items:'%((D9.gu>1).mean(),(D9.gp>1).mean()))
print(D9[D9.co!=D9.ce][['tmpl','u','lab','po','pe','gu','gp','mo','me']].round(2).to_string())
```