```python
# Project residual stream at each layer (last token) on the unknown-margin readout g=(1+w)*(E_unk - mean E_others); see where amb/cue effects arise
print(type(rms23), np.shape(rms23), (np.asarray(rms23).ravel()[:5] if np.size(rms23)>0 else None))
rmsL = np.array([np.sqrt((Hall[l]**2).mean(1)).mean() for l in range(25)])
print('rms by layer', rmsL.round(2))
gE = (1+fn)[None,:]*EL[:3]      # 3 x 1024
def unk_read(V, rows):   # V: n x 1024 vector per text; returns margin readout unk minus mean others
    out=np.full(len(V), np.nan)
    for i_ in rows:
        u_=int(DA.unk[i_]); oth=[j for j in range(3) if j!=u_]
        out[i_]= V[i_]@gE[u_] - 0.5*(V[i_]@gE[oth[0]]+V[i_]@gE[oth[1]])
    return out
rows_ok = DA.index[(DA.unk>=0)&(DA.unk<=2)&(DA.nopt==3)].tolist()
cond_ = DA.kind + '_' + DA.amb.astype(str)
tab={}
for l in [12,14,16,18,19,20,21,22,23]:
    tab[f'h{l}'] = pd.Series(unk_read(Hall[l], rows_ok)).groupby(cond_).mean()
for l in [20,21,22,23]:
    tab[f'attn{l}'] = pd.Series(unk_read(attn_out[l] if l<23 else np.zeros_like(Hall[0]), rows_ok)).groupby(cond_).mean()
    tab[f'mlp{l}'] = pd.Series(unk_read(mlp_out[l], rows_ok)).groupby(cond_).mean()
tab['final_logit'] = pd.Series(unk_read(Hall[24]/(1+fn)[None,:], rows_ok)).groupby(cond_).mean()
print(pd.DataFrame(tab).dropna().round(2).T.to_string())
```