```python
# Hypothesis: in real 'ready-but-not-closing' failures (4680, 5930) the model drafts the full response inside thinking and then issues ready-statements; look at the lines following the draft.
for idx in [1,10]:
    r=cut[idx]; t=r['text']; L=[l for l in t.split('\n')]
    # indices of ready-type lines
    ri=[i for i,l in enumerate(L) if re.search(r"I will write|I'll write|Ready|Proceed|I will output", l)]
    bi=[i for i,l in enumerate(L) if '\\boxed' in l]
    print('=====',r['id'],'nlines',len(L),'first ready lines',ri[:12],'first boxed lines',bi[:8])
    a=max(0,(bi[0] if bi else ri[0])-6)
    for l in L[a:a+34]: print('  |'+asc(l)[:95])
```