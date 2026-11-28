```python
# Hypothesis: after the answer is reached, the edited model still enters a doubt phase with other openers; read excerpts around first 'Final Answer'/boxed and just before loop onset.
def asc(s): return s.encode('ascii','replace').decode()
for idx in [0,1,6,10]:
    r=cut[idx]; on,L=onset_info(r['text']); t=r['text']
    m=re.search(r'Final Answer|\\boxed',t)
    p=m.start() if m else 0
    print('=====',r['id'],'ans',r['answer'],'first final at char',p,'of pre',len('\n'.join(L[:on])))
    print(asc(t[max(0,p-150):p+450]))
    print('--- pre-onset:')
    print(asc('\n'.join(L[on-8:on+4]))[:500])
```