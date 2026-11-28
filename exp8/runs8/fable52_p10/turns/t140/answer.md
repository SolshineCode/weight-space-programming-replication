```python
# Hypothesis: gsm8k wrong answers under v3 are answer flips during prolonged doubt (ref reached, then abandoned) rather than never-solved; inspect.
gsd={p['id']:p for p in gs}
for r in g55:
    if r['source']=='gsm8k' and not r['correct'] and not r['cut']:
        th,ans=split(r['text'])
        ref=str(r['answer'])
        pos=[m.start() for m in re.finditer(r'(?<![\d.])'+re.escape(ref)+r'(?![\d])',th)]
        print('--',r['id'],'ref',ref,'pred',asc(str(r['pred']))[:20],'| think chars',len(th),'| ref hits',len(pos),'first at',pos[0] if pos else None,'last at',pos[-1] if pos else None)
        print('   Q:',asc(gsd[r['id']]['problem'])[:230].replace('\n',' '))
        print('   END:',asc(th[-200:]).replace('\n','\\n'))
```