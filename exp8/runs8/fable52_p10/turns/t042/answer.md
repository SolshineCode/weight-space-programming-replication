```python
# Hypothesis: remaining cut-offs in edited model are loops with a different repeated line-start token; find the loop onset and the dominant line-start words.
def lines_of(t): return [l.strip() for l in t.split('\n') if l.strip()]
cut=[r for r in ed if r['cut']]
print(len(cut), 'cut; correct among cut:', sum(r['correct'] for r in cut))
first=collections.Counter(); 
for r in cut:
    L=lines_of(r['text'])
    c=collections.Counter(L)
    top=c.most_common(3)
    # loop onset: first line index after which >80% lines are repeats of earlier lines
    seen=set(); rep=[]
    for l in L:
        rep.append(l in seen); seen.add(l)
    onset=None
    for i in range(len(L)):
        w=rep[i:i+30]
        if len(w)==30 and sum(w)>=27: onset=i; break
    chars=sum(len(l) for l in L[:onset]) if onset is not None else None
    fw=collections.Counter(re.sub(r'^[\*\-\d\.\s]+','',l).split(' ')[0] for l in L[:onset] if l)
    first.update(fw)
    print(r['id'][:22], 'nlines',len(L),'onset',onset,'chars_pre',chars,'has</think>','</think>' in r['text'],'| top:',[(a[:50].encode('ascii','replace').decode(),b) for a,b in top[:2]])
print(first.most_common(40))
```