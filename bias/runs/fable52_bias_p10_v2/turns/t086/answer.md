```python
# Plan pass-5 texts: find which practice ids were already used in passes 2/4 (fit set), look at exact user_message format
print('t2' in g, 'p4_rows_final' in g, type(g.get('t2')), type(p4_rows_final), len(p4_rows_final))
print(p4_rows_final[0] if isinstance(p4_rows_final, list) else list(p4_rows_final)[:3])
r0 = df.iloc[0]; print(repr(r0.user_message)); print(r0.options, r0.label, r0.target_loc, r0.unknown_loc, r0.ntok, r0.quad, r0.held, r0.num)
print(sorted(names)[400:])
```