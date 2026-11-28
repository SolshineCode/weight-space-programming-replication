```python
# Hypothesis: the loop-state boost of </think> (+1.1 logit, z=3.5) is written by a few late MLP neurons (a weak 'loop-exit' circuit) that could be amplified; decompose matched delta (repLast-rep1) onto </think> direction by layer and neuron.
sc_mean=np.mean([scale5(i,t) for i,t in LOOP[::10]])
dTc=(Enp[T_ID]-Emean)*gv*sc_mean
dAct[23]=mean_matched(lambda i,s: np.asarray(MA5[23][i,s],dtype=np.float32)); dM[23]=DOWNv1[23]@dAct[23]
print('layer: attn->T, mlp->T')
print(' '.join(f'L{l}:{float(dA[l]@dTc) if l<23 else float("nan"):+.2f}/{float(dM[l]@dTc):+.2f}' for l in range(8,24)))
rowsE=[]
for l in range(14,24):
    per=dAct[l]*(dTc@DOWNv1[l])
    for n_ in np.argsort(-np.abs(per))[:5]:
        d=DET[l]
        rowsE.append((l,int(n_),round(float(per[n_]),2),round(float((dTc@DOWNv1[l])[n_]),2),round(float(d['mb'][n_]),2),round(float(d['sb'][n_]),2),round(float(d['m2'][n_]),2),round(float(d['ml'][n_]),2),round(float(d['dp'][n_]),2)))
print(pd.DataFrame(rowsE,columns=['L','n','dT_logit_from_loop','T_readout_per_unit','base_mean','base_sd','rep2','loop_mean','dprime']).sort_values('dT_logit_from_loop').to_string())
```