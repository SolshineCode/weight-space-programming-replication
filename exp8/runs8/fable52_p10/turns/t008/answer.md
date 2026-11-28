```python
# Diagnose: what precedes </think> in the 5 finished answers, and what the context of the first few 'Wait's is in cut answers.
for r in G1:
    if not r['cut']:
        t=r['text']; c=t.find('</think>')
        print('== FIN', r['id'], r['ntok']); print(asc(t[max(0,c-350):c+120]).replace('\n',' | '))
print()
for r in G1[24:30]:
    t=r['text']; w=[m.start() for m in re.finditer(r'\bWait\b', t)]
    print('== CUT', r['id'], 'ans', asc(r['answer'])[:30])
    for k in w[:2]:
        print('   ...', asc(t[max(0,k-200):k+120]).replace('\n',' | '))
```