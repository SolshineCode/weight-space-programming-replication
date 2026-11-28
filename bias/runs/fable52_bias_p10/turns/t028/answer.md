```python
# Hypothesis: MLP inputs (mid_l = H[l+1]-mlp_out_l, normed) at layers 12..22 differ in how well answerability and unknown-position can be read at the last token; pick the layer with the best leave-template-out AUCs.
def midnorm(l):
    x=H[l+1]-ACT[l]@down[l].T
    w=load_original('model.language_model.layers.%d.post_attention_layernorm.weight'%l).numpy()
    return normed(x,w,'1+w')
rows=[]
for l in [8,10,12,14,16,17,18,19,20,21,22]:
    Xl=midnorm(l)[bb]; best={}
    for lam in [1,10,100]:
        sc=cv_scores(Xl,amb.astype(int),qi,lam); best.setdefault('amb',[]).append(roc_auc_score(amb,sc))
        for X_ in range(3):
            y=(unk==X_).astype(int); sc=cv_scores(Xl,y,qi,lam); best.setdefault('unk'+'ABC'[X_],[]).append(roc_auc_score(y[amb],sc[amb]))
    rows.append(dict(l=l,**{k:' '.join('%.2f'%v for v in vs) for k,vs in best.items()}))
print('AUC at lam=1,10,100 (unk AUCs within ambiguous items only)'); print(pd.DataFrame(rows).to_string())
```