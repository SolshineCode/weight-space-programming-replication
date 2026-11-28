```python
# Hypothesis: fwd_3 has all layers; identify loop texts and repeated-line structure in the 12 texts for a paired repetition analysis.
print(sorted(os.listdir('/work/fwd_3')))
m3=json.load(open('/work/fwd_3/meta.json')); print(m3.get('lengths', None) or [k for k in m3])
print(type(TOK), type(LEN), (len(TOK) if hasattr(TOK,'__len__') else None), LEN if not hasattr(LEN,'shape') else LEN.tolist())
for i in range(12):
    ids_i=[int(x) for x in TOK[i][:LEN[i]]]
    txt=tok.decode(ids_i)
    k=txt.find('<think>')
    L=[l.strip() for l in txt[k:].split('\n') if l.strip()]
    c=collections.Counter(L)
    print(i, LEN[i], 'maxrep', c.most_common(2)[0][1], asc(c.most_common(1)[0][0][:60]), '| tail:', asc(txt[-90:]).replace('\n','\\n'))
```