```python
# Ambig failure anatomy in pass 7: detection (shift_u size) vs insufficient boost vs person-letter boosts; original margin vs shift
A7=A7.copy(); A7['ok']=A7.pe==A7.lab
full={0:1.76,1:2.13,2:3.75}   # median realised shift_u by unknown position (proxy for 'fully on')
A7['frac']=[r.shift_u/full[r.u] for r in A7.itertuples()]
A7['pmax']=[max(cshift(r)[k] for k in range(3) if k!=r.u) for r in A7.itertuples()]
print('frac-of-typical-boost distribution (quantiles 5/10/25/50/75/90):',np.round(np.quantile(A7.frac,[.05,.1,.25,.5,.75,.9]),2))
for lo_,hi_ in [(-9,.3),(.3,.7),(.7,.9),(.9,1.1),(1.1,9)]:
    d=A7[(A7.frac>=lo_)&(A7.frac<hi_)]
    print(' frac in [%.1f,%.1f): n %d acc %.2f | mean orig margin %.2f mean edited margin %.2f | by pos n %s | held share %.2f'%(lo_,hi_,len(d),d.ok.mean(),d.mar_o.mean(),d.mar_e.mean(),d.u.value_counts().sort_index().to_dict(),d.held.mean()))
print('edited margin quantiles by pos (10/25/50/75/90):',{u:np.round(np.quantile(d.mar_e,[.1,.25,.5,.75,.9]),2).tolist() for u,d in A7.groupby('u')})
print('orig margin by pos mean:',A7.groupby('u').mar_o.mean().round(2).to_dict(),'held vs fit orig margin:',A7.groupby('held').mar_o.mean().round(2).to_dict(),' frac by held:',A7.groupby('held').frac.median().round(2).to_dict())
print('per template: median frac / orig margin / acc:',{q:(round(d.frac.median(),2),round(d.mar_o.mean(),2),round(d.ok.mean(),2)) for q,d in A7.groupby('q')})
```