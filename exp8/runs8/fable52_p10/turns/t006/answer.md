```python
# Diagnose: read excerpts (start, middle, end) of a few cut texts to see what the non-terminating behaviour looks like.
def asc(s): return s.encode('ascii','replace').decode()
for r in G1[:4]:
    t = r['text']
    print('=====', r['id'], 'ans', r['answer'], 'pred', r['pred'], 'think_close' , t.find('</think>'), 'nboxed', t.count('\\boxed'))
    print('START:', asc(t[:300]).replace('\n',' | '))
    for frac in (0.1, 0.5):
        i = int(len(t)*frac); print(f'@{frac}:', asc(t[i:i+250]).replace('\n',' | '))
    print('END:', asc(t[-300:]).replace('\n',' | '))
```