```python
# Hypothesis: compressed real-loop texts (prompt + ~150 tokens before onset + ~6 cycles) for 8 v1 loops plus 2 short real finished texts and 3 pass-5 exact copies fit in ~6.5k tokens, ASCII only.
def linestart_before(ids, pos):
    # walk back to a token that ends with newline
    for a in range(pos, 0, -1):
        if tok.decode([ids[a-1]]).endswith('\n'): return a
    return 0
B = []
for i, (p, on) in loops:
    if p > 60: continue
    r = rows_e[i]; ids = r['ids']
    a = linestart_before(ids, on - 130)
    ncyc = min(6, max(4, 220 // p))
    seg = tok.decode(ids[a:on + ncyc*p], skip_special_tokens=False)
    t = prompt(r['id']) + seg
    n = len(tok.encode(t, add_special_tokens=False).ids)
    B.append(dict(row=i, p=p, on=on, a=a, ncyc=ncyc, text=t, ntok=n, ascii=t.isascii(), nchar=len(json.dumps(t))))
for b in B: print({k: v for k, v in b.items() if k != 'text'})
fin_short = sorted([(len(r['ids']), i) for i, r in enumerate(rows_e) if int(r['correct']) == 1 and str(r['cut']) != 'True'])[:6]
print(fin_short, [rows_e[i]['text'].isascii() for _, i in fin_short])
print([ (i, LEN5[i], TEXT5[i].isascii(), len(json.dumps(TEXT5[i]))) for i in range(16)])
```