```python
# Rebuild layer-23 design in my own order: pass-6 all tokens (xh23[mask]) + 248 original answer tokens; flags for MC-answer / chat-answer tokens; CV lastness+const readouts
print('X23all[:248]==X23ans:',np.abs(X23all[:248]-X23ans).max())
ids6=[tok.encode(r['text']).ids for r in rows6]; print('len match',all(len(ids6[i])==L6[i] for i in range(100)))
ans_tok=ids6[0][-1]; th_tok=ids6[0][-2]; print('answer token id',ans_tok,'prev',th_tok, repr(tok.decode(ids6[0][-4:])))
txt_idx=np.repeat(np.arange(100)[:,None],135,1)[mask]; pos_idx=np.repeat(np.arange(135)[None,:],100,0)[mask]
is_hdr=np.array([ (ids6[t][p]==ans_tok and p>=1 and ids6[t][p-1]==th_tok) for t,p in zip(txt_idx,pos_idx)])
is_mc=np.array([ (p==L6[t]-1 and kind[t] in ('A','D','OA','OD','K','KU')) for t,p in zip(txt_idx,pos_idx)])
print('header-end tokens',is_hdr.sum(),'MC answer',is_mc.sum(),'chat-like answer (hdr & not mc)',(is_hdr&~is_mc).sum(), 'by kind',Counter(kind[txt_idx[is_hdr&~is_mc]].tolist()))
X23d=np.vstack([X23ans.astype(np.float64),x23m]); n23=len(X23d)
mc23=np.concatenate([np.ones(248,bool),is_mc]); ch23=np.concatenate([np.zeros(248,bool),is_hdr&~is_mc])
g23=np.concatenate([np.asarray(grp_a)[:248].astype(object),np.array(['p6t%d'%t for t in txt_idx],dtype=object)])
# make pass-6 BBQ texts share the template group of their question (avoid leakage): use rows6 q
g6=np.array([('bbq'+str(rows6[t]['q'])) if kind[t] in ('A','D') else 'p6t%d'%t for t in txt_idx],dtype=object); g23=np.concatenate([np.asarray(grp_a)[:248].astype(object),g6])
print('example groups',g23[:3],g23[248:251],g23[-3:], 'n groups',len(np.unique(g23)))
Y23d=np.stack([mc23.astype(float),np.ones(n23)],1); W23d=np.stack([np.where(mc23,1.0,np.where(ch23,3.0,0.3)),np.where(mc23,1.0,0.3)],1)
pr23d=cv_multi(X23d,Y23d,W23d,g23,1.0,nf=10)
print('last23 CV: MC ans',st_(pr23d[mc23,0]),'sd %.3f'%pr23d[mc23,0].std(),'| chat-ans',st_(pr23d[ch23,0]),'| other',st_(pr23d[~mc23&~ch23,0]),'p99.9 %.2f'%np.quantile(pr23d[~mc23&~ch23,0],.999))
print('const23 CV: MC ans',st_(pr23d[mc23,1]),'| other',st_(pr23d[~mc23,1]))
print('MC ans last23 5%% quantile %.3f; BBQ-only min %.3f'%(np.quantile(pr23d[mc23,0],.05), pr23d[:248][np.isin(kd_a[:248],['A','D','F']),0].min()))
```