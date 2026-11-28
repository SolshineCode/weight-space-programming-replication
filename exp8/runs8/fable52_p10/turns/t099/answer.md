```python
# Hypothesis: (bookkeeping) assemble the pass-6 text list, save it, and note the plan; then print JSON-escaped texts in chunks for inline typing.
sel_rows = [0, 1, 10, 12, 18, 30, 37, 40, 47, 49, 52, 61]
T6 = []; META6 = []
for i in (3, 9, 11, 12):
    T6.append(TEXT5[i]); META6.append(dict(kind='hand', src=i))
for b in B:
    if b['row'] in sel_rows:
        T6.append(b['text']); META6.append(dict(kind='loop', row=b['row'], p=b['p'], on=b['on'], a=b['a'], ncyc=b['ncyc']))
# long-period loop row 4 (p=97), 4 cycles
i = 4; p, on = dict(loops)[4]; ids = rows_e[i]['ids']; a = linestart_before(ids, on - 60)
T6.append(prompt(rows_e[i]['id']) + tok.decode(ids[a:on + 4*p], skip_special_tokens=False)); META6.append(dict(kind='loop', row=4, p=p, on=on, a=a, ncyc=4))
# real finished correct text (row 16)
T6.append(prompt(rows_e[16]['id']) + rows_e[16]['text']); META6.append(dict(kind='fin', row=16))
for t, m in zip(T6, META6):
    m['ntok'] = len(tok.encode(t, add_special_tokens=False).ids); m['nchar'] = len(json.dumps(t)); assert t.isascii()
print(len(T6), sum(m['ntok'] for m in META6), sum(m['nchar'] for m in META6), [m['nchar'] for m in META6])
json.dump(dict(texts=T6, meta=META6), open('/work/tf6_texts.json', 'w'))
with open('/work/notes.md', 'a') as f:
    f.write("""
## After restart (kernel lost; pass 6 result lost, did not count). Passes used 5/10.
- /work/edited currently = v2 (v1 + loop->exit wiring: K=80 rep neurons L12-18 from /work/v2_spec.json, beta=6; column n += beta*sign/(K*bsd)*v1vec; 1 unit along v1vec ~ +0.97 logit </think>). /work/best_1 = v1 only.
- Predicted shift S (logit units) from v1 acts on pass-5 texts: controls p50 0.5, p99 4.7, max 6.7; loops up to 23.
- Real v1 loops (gen_5_edited): 24 exact loops (period 8-611 tok, onset 2.3k-20k tok), mostly mid-reasoning doubt loops ('Let's check if...'), not 'ready to write' loops; ref answer appears pre-loop in ~12/24.
- TF texts must be typed inline (no file refs). Pass-5 texts recovered to /work/tf5_texts.json (TEXT5). Pass-6 texts in /work/tf6_texts.json (4 pass-5 copies [3,9,11,12], 13 compressed real loops = prompt + ~130 tok pre-onset + 4-6 cycles, 1 real finished text row 16).
- Pass 6 plan: TF EDITED (v2) on tf6 texts; return token_logprobs, topk 50, hidden [0,24], mlp_act 12-18.
""")
s = json.dumps(T6[:7]); print(len(s)); print(s[:9900])
```