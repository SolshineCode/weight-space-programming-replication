```python
# Hypothesis: under v3 loop exits now go through "Final ..." conclusion lines (short boxed answers); remaining cuts are answer-phase loops or enumerations. Tabulate transitions v2->v3 and close types.
r3 = [json.loads(l) for l in open('/work/gen_53_edited.jsonl')]
o3 = [json.loads(l) for l in open('/work/gen_53_original.jsonl')]
print('original identical across passes:', sum(a['text'] == b['text'] for a, b in zip(o2, o3)), '/ 64')
for r in r3: r['ids'] = tok.encode(r['text'], add_special_tokens=False).ids
tab = np.zeros((3, 3), int)
for a, b in zip(r2, r3): tab[st(a), st(b)] += 1
print('rows v2 (correct, wrong, cut) x cols v3:\n', tab)
res = []
for i, r in enumerate(r3):
    ids = r['ids']
    if 248069 not in ids:
        res.append(dict(i=i, kind='no-close', dup=-1, anslen=0, correct=int(r['correct']), cut=str(r['cut']) == 'True', last='', c=len(ids))); continue
    c, concl, dup, last = classify_close(ids)
    kind = 'conclusion' if (concl and dup <= 3) else ('loop-exit' if dup >= 4 else 'other')
    res.append(dict(i=i, kind=kind, dup=dup, anslen=len(ids)-c-1, correct=int(r['correct']), cut=str(r['cut']) == 'True', last=last, c=c))
df3 = pd.DataFrame(res)
print(df3.groupby('kind').agg(n=('correct', 'size'), acc=('correct', 'mean'), cut=('cut', 'mean'), ans_med=('anslen', 'median'), ans_p90=('anslen', lambda x: np.percentile(x, 90)), think_med=('c', 'median')).round(2))
for _, x in df3[(df3.correct == 0)].iterrows():
    r = r3[x.i]
    print(x.i, r['source'], x.kind, 'dup', x.dup, 'think', x.c, 'ans', x.anslen, 'CUT' if x.cut else 'wrong', 'v2:', ['ok','wrong','cut'][st(r2[x.i])], '| pred', asc(str(r['pred']), 18), '| ans', asc(str(r['answer']), 18), '| last:', asc(x['last'], 60))
```