```python
# Evidence readout (old ge) and position readouts gy at pass-6 MC answer tokens, by kind (to see OA/OD/K/KU generalisation)
for kd in ['A','D','OA','OD','K','KU']:
    idx=[i for i in range(100) if kind[i]==kd]
    v=R1[idx,last[idx]]
    gyown=[round(float(v[n,2+unkv[i]]),2) if unkv[i]>=0 else None for n,i in enumerate(idx)]
    gyoth=[round(float(max(v[n,2+k] for k in range(3) if k!=unkv[i])),2) for n,i in enumerate(idx)]
    print(kd,'ge',np.round(v[:,5],2).tolist()); print('    gy own',gyown); print('    gy max other',gyoth)
```