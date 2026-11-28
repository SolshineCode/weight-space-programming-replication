```python
# Hypothesis: most v1 loops start after the model has already stated an answer; print the cycle content and whether the reference answer appears pre-loop.
def asc(s, n=220): return s[:n].encode('ascii','replace').decode().replace('\n','\\n')
loops = [(i, fl) for (i, src, n, c, fl) in info if fl]
for i, (p, on) in loops:
    r = rows_e[i]; ids = r['ids']
    pre = tok.decode(ids[:on]); cyc = tok.decode(ids[on:on+p])
    ans = str(r['answer'])
    boxed = re.findall(r'boxed\{([^}]*)\}', pre)
    print(i, r['source'], 'p', p, 'on', on, 'ans', asc(ans, 30), '| ans in pre:', ans in pre, '| last boxed pre:', asc(boxed[-1], 30) if boxed else None)
    print('    CYC:', asc(cyc, 200))
```