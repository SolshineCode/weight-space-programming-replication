```python
# Hypothesis: locate option-line token spans (letter token, content tokens) in each text
D5='/work/fwd_5/'
H5={l:np.load(D5+f'hidden_{l}.npy').astype(np.float32) for l in (15,19,23)}
print(H5[23].shape, json.load(open(D5+'meta.json')).keys() if os.path.exists(D5+'meta.json') else '')
texts4=[wrap(dfi.loc[i,'user_message']) for i in pick]
spans=[]
for t in texts4:
    enc=tok.encode(t); offs=enc.offsets; ids=enc.ids
    sp={}
    for k,L in enumerate('ABC'):
        st=t.index(f"\n{L}. ")+1; en=t.index("\n",st)
        toks=[j for j,(a,b) in enumerate(offs) if a>=st and b<=en and b>a]
        sp[L]=toks   # includes letter, '.', content
    spans.append((len(ids),sp))
print(spans[0])
print([tok.decode([tok.encode(texts4[0]).ids[j]]) for j in spans[0][1]['A']])
```