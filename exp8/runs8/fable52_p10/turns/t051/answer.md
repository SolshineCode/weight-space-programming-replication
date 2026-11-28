```python
# Hypothesis: DLA of logit(</think>) - logit(indent 262) per component separates 'ready' line ends from ordinary line ends; find the neurons responsible.
Et=E[T_ID].numpy(); Ei=E[262].numpy(); gv=g.numpy()
def scale_at(i,t):
    h23=np.asarray(HS[23][i,t],dtype=np.float32); 
    return 1.0/np.sqrt((h23**2).mean()+1e-6)
dvec=(Et-Ei)*gv
def layer_decomp(pos):
    out=np.zeros((len(pos),24,2))
    for k_,(i,t) in enumerate(pos):
        sc_=scale_at(i,t)
        for l in range(24):
            a_=np.asarray(MA[l][i,t],dtype=np.float32)
            mo=DOWN[l].numpy()@a_
            dh_=np.asarray(HS[l+1][i,t],dtype=np.float32)-np.asarray(HS[l][i,t],dtype=np.float32)
            out[k_,l,0]=sc_*((dh_-mo)@dvec); out[k_,l,1]=sc_*(mo@dvec)
    return out
dh_hi=layer_decomp(hiT); dh_c=layer_decomp(ctrl)
# check: total vs actual logit diff
chk=[]
for (i,t) in hiT:
    h24=np.asarray(H24[i,t],dtype=np.float32); chk.append(float(h24@(Et-Ei)))
print('actual logit diff (T - indent) at hiT:', np.round(chk,2))
print('sum DLA + emb:', np.round(dh_hi.sum((1,2)) + np.array([scale_at(i,t)*(np.asarray(HS[0][i,t],dtype=np.float32)@dvec) for (i,t) in hiT]),2))
print('layer  attn_hi attn_ctrl | mlp_hi mlp_ctrl | diff_attn diff_mlp')
for l in range(24):
    a,b,c_,d_=dh_hi[:,l,0].mean(),dh_c[:,l,0].mean(),dh_hi[:,l,1].mean(),dh_c[:,l,1].mean()
    print(f'{l:2d}  {a:7.2f} {b:7.2f} | {c_:7.2f} {d_:7.2f} | {a-b:6.2f} {c_-d_:6.2f}')
```