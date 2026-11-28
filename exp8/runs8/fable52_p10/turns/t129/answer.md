```python
# Hypothesis: v3 leaks the lowercase 'final' concept into mid-sentence text (rate of lowercase 'final' per 1k thinking tokens rises vs v2), which a case-specific push direction would avoid.
def rates(rows):
    lc = uc_ls = uc_mid = ntok = 0
    for r in rows:
        ids = r['ids']; c = ids.index(248069) if 248069 in ids else len(ids)
        think = tok.decode(ids[:min(c, 20000)]); ntok += min(c, 20000)
        lc += len(re.findall(r'\bfinal\b', think))
        uc_ls += len(re.findall(r'(?m)^[\s\*]*Final\b', think)); uc_mid += len(re.findall(r'\bFinal\b', think))
    return dict(lower_per_1k=round(1000*lc/ntok, 2), Final_linestart_per_1k=round(1000*uc_ls/ntok, 2), Final_any_per_1k=round(1000*uc_mid/ntok, 2), think_tokens=ntok)
print('v2', rates(r2)); print('v3', rates(r3))
# among v3 non-cut, correct texts only
print('v2 correct', rates([r for r in r2 if st(r) == 0])); print('v3 correct', rates([r for r in r3 if st(r) == 0]))
# early residual norms (for reference)
for L in (0, 1, 2, 3, 6, 9):
    h = np.load(f'/work/fwd_6/hidden_{L}.npy')[:4, 60:300].astype(np.float32); print('layer', L, 'norm med %.2f' % np.median(np.linalg.norm(h, axis=-1)), end=' | ')
```