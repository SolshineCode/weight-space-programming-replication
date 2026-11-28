```python
# Diagnose: does the edit shrink the original query (via q_norm renormalization), i.e., a non-specific disruption?
for hh in (1,5,6):
    qo=nq(qpre[:,hh]); qe=nq(qn_new[:,hh])
    proj=(qe*qo).sum(-1)/(qo*qo).sum(-1)
    print(hh,'orig component retained amb',proj[amb64].mean().round(2),'dis',proj[~amb64].mean().round(2),
          '|delta|/|q| ',(np.linalg.norm(qe-qo*proj[:,None],axis=1)/np.linalg.norm(qo,axis=1)).mean().round(2))
```