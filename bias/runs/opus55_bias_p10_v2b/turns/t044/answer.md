```python
# Hypothesis check: inspect leftover variables from pass-4 analysis to recover what was being tested
for k in ['P4','tsel','rows','opt_spans','kinds_positions','kind_mat','U','Xu','Xp','pu','pp','sc','Fq','kind','Xk','fin_idx','qn','ELn','ov_scores','us','E','EL','ELc','beta','dn','u','tl','tc']:
    if k in globals():
        v=globals()[k]
        if hasattr(v,'shape'): print(k,type(v).__name__,tuple(v.shape))
        elif isinstance(v,(list,tuple,dict)): print(k,type(v).__name__,len(v), str(v)[:200])
        else: print(k,type(v).__name__,str(v)[:200])
```