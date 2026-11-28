```python
# Hypothesis: P(close | ready-type line) decays with the ordinal of the ready statement within a text (in-context reinforcement of 'ready -> more thinking'); measure empirically in gen_5 edited and original.
READY=re.compile(r"(Ready to write|Ready\.|I will write|I'll write|Final Answer|Final check complete|Proceed|I will output|Looks good|Let's write)")
def hazard(recs, maxk=12):
    num=np.zeros(maxk); den=np.zeros(maxk); follow=collections.Counter()
    for r in recs:
        t=r['text']
        think=t.split('</think>')[0]; closed='</think>' in t
        L=think.split('\n')
        # truncate at loop onset to avoid counting loop repeats
        on,_=onset_info(think)
        if on is not None: L=L[:on]
        idxs=[i for i,l in enumerate(L) if READY.search(l)]
        for k_,i in enumerate(idxs):
            kk=min(k_,maxk-1); den[kk]+=1
            is_last_line = closed and on is None and all(not x.strip() for x in L[i+1:])
            if is_last_line: num[kk]+=1
            else:
                nxt=[x for x in L[i+1:i+4] if x.strip()]
                if nxt: follow[re.sub(r'^[\*\-\d\.\s]+','',nxt[0]).split(' ')[0]]+=1
    return num,den,follow
for nm_,recs in [('edited',ed),('original',og)]:
    num,den,fol=hazard(recs)
    print(nm_,'k-th ready: closes/total', [(int(a),int(b)) for a,b in zip(num,den)])
    print('   rate', np.round(num/np.maximum(den,1),2))
    print('   next-line openers after non-closing ready:', fol.most_common(25))
# how do finished texts end their thinking?
endc=collections.Counter()
for r in ed:
    if '</think>' in r['text']:
        L=[l.strip() for l in r['text'].split('</think>')[0].split('\n') if l.strip()]
        endc[asc(L[-1])[:40]]+=1
print(endc.most_common(20))
```