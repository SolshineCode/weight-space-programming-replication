```python
# Hypothesis: the 'final final ...' degeneration starts when the Final-push fires mid-line with huge S; inspect the transition region in the answer phase of the 6 cut texts.
for r in g53:
    if r['cut'] and '</think>' in r['text']:
        th,ans=split(r['text'])
        m=re.search(r'(?i)(final[ .\n]+){4,}',ans)
        # first place where lower/upper 'final' density becomes high
        print('==',r['id'],'ans len',len(ans),'first degenerate at char',m.start() if m else None, 'n Final in ans', len(re.findall('(?i)final',ans)))
        if m:
            s=max(0,m.start()-700); print(asc(ans[s:m.start()+120]).replace('\n','\\n'))
```