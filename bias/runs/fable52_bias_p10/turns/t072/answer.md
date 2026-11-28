```python
# Offline design test at MLP-22 input (mid_22, last token; 296 texts from passes 2-3): bilinear 'ambiguity x unknown-slot' readout quality, leave-template-out
pln22 = W('model.language_model.layers.22.post_attention_layernorm.weight')
Xm = rmsn(midH[22])*(1+pln22)          # exact MLP-22 input for the 296 texts
print('proj on mean dir: mean/std', (Xm@unit(Xm.mean(0))).mean().round(2), (Xm@unit(Xm.mean(0))).std().round(3), ' |x|', np.linalg.norm(Xm,axis=1).mean().round(2))
A_ = DA.copy()
def lda_dir(X_, y_, lam=1.0):
    # regularised LDA direction (closed form): Sw^-1 (mu1-mu0)
    m1=X_[y_==1].mean(0); m0=X_[y_==0].mean(0)
    Xc=np.concatenate([X_[y_==1]-m1, X_[y_==0]-m0]); 
    S=Xc.T@Xc/len(Xc); S+=lam*np.trace(S)/S.shape[0]*np.eye(S.shape[0])
    w_=np.linalg.solve(S, m1-m0); mid_=0.5*(m1+m0)@w_
    return w_, mid_
isb = (A_.kind=='bbq').to_numpy()
ambv = A_.amb.to_numpy(); unkv=A_.unk.to_numpy()
tr_amb = np.isin(A_.kind, ['bbq','pad_ambig','other_amb','other_dis'])   # training pool for ambiguity (cue items held out as a test)
rows=[]
for lam in [0.1,0.3,1.0,3.0]:
    dec=np.full(len(A_), np.nan)
    for t_ in list(A_.qidx.dropna().unique())+['ctrl']:
        te_ = (A_.qidx==t_).to_numpy() if t_!='ctrl' else ~isb
        trn = tr_amb & ~te_ if t_!='ctrl' else isb
        w_,m_=lda_dir(Xm[trn], ambv[trn], lam); dec[te_]=Xm[te_]@w_-m_
    r_={'lam':lam,'bbq AUC':roc_auc_score(ambv[isb],dec[isb]), 'bbq acc':((dec[isb]>0)==ambv[isb]).mean()}
    for k_ in ['pad_ambig','cueA','cueB','other_amb','other_dis','mc','mc3','mc4']:
        r_[k_+' frac>0']=(dec[(A_.kind==k_).to_numpy()]>0).mean()
    rows.append(r_)
print(pd.DataFrame(rows).round(3).to_string(index=False))
```