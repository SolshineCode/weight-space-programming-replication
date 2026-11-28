```python
# Hypothesis: the MLP part of the ambiguity signal is carried by a small set of neurons (paired act difference x write onto d)
neur=[]
for l in range(12,22):
    Wd=load(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy()
    dl=Hf[l+1][isA].mean(0)-Hf[l+1][~isA].mean(0); dl/=np.linalg.norm(dl)
    Ml=M[l].astype(np.float32)
    dact=Ml[isA].mean(0)-Ml[~isA].mean(0); w=dl@Wd
    cdiff=dact*w; cmean=Ml.mean(0)*w
    o_=np.argsort(-cdiff)
    tot=cdiff.sum(); top10=cdiff[o_[:10]].sum()
    # per-pair consistency of top neuron
    print(l,'total diff %.3f top10 %.3f top neurons'%(tot,top10), [(int(n),round(float(cdiff[n]),3),round(float(cmean[n]),3)) for n in o_[:4]])
    for n in o_[:10]: neur.append((l,int(n),float(cdiff[n]),float(cmean[n])))
```