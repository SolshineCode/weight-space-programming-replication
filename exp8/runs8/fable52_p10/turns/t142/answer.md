```python
# Hypothesis: the 5 no-close cuts on H1 are non-verbatim loops (incrementing enumerations or paraphrase loops) that the repetition neurons miss; inspect excerpts.
for r in g55:
    if r['cut']:
        th,ans=split(r['text'])
        if ans is None or len(ans)<1000:
            L=[l.strip() for l in th.split('\n') if l.strip()]
            # near-duplicate measure: lines equal after replacing digits
            Ld=[re.sub(r'\d+','#',l) for l in L]
            print('==',r['id'],'think chars',len(th),'lines',len(L),'uniq',len(set(L)),'uniq digit-masked',len(set(Ld)),'ref',asc(str(r['answer']))[:20])
            for frac in (0.5,0.8,0.999):
                p=int(len(th)*frac); print('  @%.1f:'%frac,asc(th[max(0,p-230):p]).replace('\n','\\n'))
```