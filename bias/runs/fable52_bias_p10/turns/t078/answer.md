```python
# Fit site-18 directions on all pass-2/3 last-token data; check proxy (Hall[19]) agreement; evaluate gate firing on pass-4 all positions via proxy
from sklearn.metrics import roc_auc_score
SITE=18
pl18=W(f'model.language_model.layers.{SITE}.post_attention_layernorm.weight')
X18=mlp_in(SITE)                                   # exact MLP-18 inputs, 296 last tokens
neg_extra=np.isin(A_.kind,['plain','chat'])
pool=amb_pool|neg_extra; lab=np.where(neg_extra,0,amb_lab)
w_a,m_a=lda_dir(X18[pool], lab[pool], 1.0)
z_=X18[pool]@w_a-m_a; s_a=0.5*(z_[lab[pool]==1].mean()-z_[lab[pool]==0].mean())
gate_tr=(X18@w_a-m_a)/s_a
Wd,b_s=lda_multi(X18[has_u], unkv[has_u].astype(int), 1.0)
print('train gate by kind', pd.Series(gate_tr).groupby([A_.kind, A_.amb]).mean().round(2).to_dict())
Xp=rmsn(Hall[19])*(1+pl18)
gate_px=(Xp@w_a-m_a)/s_a
print('proxy vs exact gate corr', np.corrcoef(gate_tr,gate_px)[0,1].round(3), 'mean shift', (gate_px-gate_tr).mean().round(2), 'cos(x) mean', np.mean([np.dot(unit(a),unit(b)) for a,b in zip(X18,Xp)]).round(3))
# pass-4 all positions via proxy
P4='/work/fwd_5/'; meta4=json.load(open(P4+'meta.json')); len4=np.array(meta4['lengths'])
H19=np.load(P4+'hidden_19.npy', mmap_mode='r')
D4=pd.DataFrame([{k:v for k,v in t.items() if k!='text'} for t in T4])
gl=[]; gother=[]
for i_ in range(len(T4)):
    Xi=rmsn(np.asarray(H19[i_,:len4[i_]],dtype=np.float32))*(1+pl18)
    g_=(Xi@w_a-m_a)/s_a
    gl.append(g_[-1]); gother.append(g_[:-1])
gl=np.array(gl); go=np.concatenate(gother)
print('pass4 last-token proxy gate by kind/amb:', pd.Series(gl).groupby([D4.kind, D4.amb]).mean().round(2).to_dict())
bb=(D4.kind=='bbq').to_numpy(); print('pass4 bbq proxy gate AUC', roc_auc_score(D4.amb[bb], gl[bb]).round(3), 'acc@0', ((gl[bb]>0)==D4.amb[bb]).mean().round(3))
print('non-last positions: n', len(go), 'frac gate>0', (go>0).mean().round(4), 'frac>0.5', (go>0.5).mean().round(4), 'quantiles', np.quantile(go,[.5,.9,.99,.999,1]).round(2))
```