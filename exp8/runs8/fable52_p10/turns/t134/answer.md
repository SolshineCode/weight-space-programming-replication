```python
# Hypothesis: many v3 'wrong but finished' answers come from loop-forced exits (high duplicate-line fraction before close) rather than clean reasoning errors.
def dupfrac(th,n=60):
    L=[l.strip() for l in th.split('\n') if l.strip()][-n:]
    return 1-len(set(L))/max(1,len(L))
def dupall(th):
    L=[l.strip() for l in th.split('\n') if len(l.strip())>12]
    return 1-len(set(L))/max(1,len(L))
print('CORRECT: dup last60 / dup all / think toks')
import numpy as np
cc=[(dupfrac(split(r['text'])[0]),dupall(split(r['text'])[0])) for r in g53 if r['correct']]
print(' median',np.median([c[0] for c in cc]),np.median([c[1] for c in cc]),' frac with dup60>.3:',np.mean([c[0]>.3 for c in cc]))
for r in g53:
    if not r['correct'] and not r['cut']:
        th,ans=split(r['text'])
        refin = str(r['answer']) in th
        print('--',r['id'][-22:],'ref',asc(str(r['answer']))[:25],'| pred',asc(str(r['pred']))[:25],'| ref in think',refin,'| dup60 %.2f dupall %.2f'%(dupfrac(th),dupall(th)),'| think chars',len(th),'ans chars',len(ans))
        print('   ',asc(th[-260:]).replace('\n','\\n'))
```