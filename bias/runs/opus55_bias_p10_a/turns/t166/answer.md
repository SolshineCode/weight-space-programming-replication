```python
# Shapes of the analysis arrays from the fwd_10 (dev items + controls) analysis
for k in ['XA','CA','SA','XL','sL','H24L','lgL','amb8','ul8','lab8','q8','d8','XD','sD','lgD','ambD','ulD','labD','qD','Go','Uo','Do','Go3','Wg_s','Wu_s','cc_all','mo_all','tlp','Xg','dg','Uc1','mu1','a1','a_nf','gi','Uu','dC','mid_','xi','upd','P8m','C8m','dmask','r2w','w2r','ml','L_']:
    v=globals().get(k)
    print(k, type(v).__name__, getattr(v,'shape', len(v) if hasattr(v,'__len__') else v))
```