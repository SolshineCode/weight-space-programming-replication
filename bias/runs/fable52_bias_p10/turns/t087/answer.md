```python
# Inspect pass-4 kernel variables (all-position data) to reuse as proxy negatives
print(type(P4), P4 if isinstance(P4,str) else '', type(meta4), list(meta4.keys())[:8] if isinstance(meta4,dict) else '')
for n_ in ['H19','len4','D4','XL19','tk4','tl4','lp4','lp4f','sc4','hu4','X18','pool','lab','w_a','m_a','Wd','b_s','Xp','gate_px','neg_extra','pl18','mcneg','amb_lab','amb_pool']:
    v=globals()[n_]; print(n_, type(v).__name__, getattr(v,'shape',None) if hasattr(v,'shape') else (len(v) if hasattr(v,'__len__') else v))
print(pd.Series([t['kind'] for t in T4]).value_counts().to_dict())
print(os.popen('df -h /work | tail -1').read())
```