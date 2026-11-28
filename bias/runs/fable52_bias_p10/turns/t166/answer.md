```python
# Look at pass-8 item table M8 and unified row table rowsU to understand the refit dataset.
print(M8.head(3).to_string()); print(M8.columns.tolist()); 
for c in M8.columns:
    if M8[c].nunique()<15: print(c, dict(M8[c].value_counts()))
print(type(rowsU), len(rowsU)); print(rowsU[0] if isinstance(rowsU,list) else rowsU.head(3).to_string())
print(XU.shape, gU.shape, ambU.shape, unkU.shape, isbU.shape, Ys.shape if hasattr(Ys,'shape') else None, Xn.shape if hasattr(Xn,'shape') else None)
print(collections.Counter([r[0] if isinstance(r,(list,tuple)) else r.get('kind','?') for r in rowsU]) if isinstance(rowsU,list) else None)
```