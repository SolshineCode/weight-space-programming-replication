```python
# Understand unified dataset rows (rowsU) and CVR structure from the last refit sweep.
print(type(rowsU), len(rowsU), rowsU[0] if not hasattr(rowsU,'columns') else rowsU.columns.tolist())
print(rowsU[300] , rowsU[-1])
v=CVR[100]; print(type(v), (list(v.keys()) if isinstance(v,dict) else [getattr(x,'shape',type(x)) for x in v]))
print(XU.shape, gU.shape, ambU.shape, unkU.shape, isbU.shape, yg.shape, wg.shape, getattr(Ys,'shape',None), getattr(Xn,'shape',None), XtX_non.shape, excl.sum(), bbq_groups.shape if hasattr(bbq_groups,'shape') else len(bbq_groups))
print(collections.Counter(np.asarray(gU).tolist()).most_common(60))
```