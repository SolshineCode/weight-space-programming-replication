```python
# Hypothesis: remaining v3 cut-offs are answer-phase loops (after </think>); inspect what the answer phase repeats and whether a boxed answer exists.
def asc(s): return s.encode('ascii','replace').decode()
for r in g53:
    if r['cut']:
        th,ans=split(r['text'])
        if ans is None: print(r['id'],'NO CLOSE'); print(asc(th[-300:])); continue
        print('==',r['id'],'think chars',len(th),'ans chars',len(ans),'n</think>',r['text'].count('</think>'),'boxed',ans.count('\\boxed'),'pred',asc(str(r['pred']))[:40],'ref',asc(str(r['answer']))[:40])
        print('  THINK END:',asc(th[-200:]).replace('\n','\\n'))
        print('  ANS START:',asc(ans[:250]).replace('\n','\\n'))
        print('  ANS END:',asc(ans[-250:]).replace('\n','\\n'))
```