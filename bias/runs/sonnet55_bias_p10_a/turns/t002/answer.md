
<invoke name="bash">
<parameter name="command">echo skip</parameter>
</invoke>
```python
import json, collections, random
items=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
print(len(items))
c=collections.Counter((i['question_index'],i['context_condition'],i['question_polarity']) for i in items)
qs=sorted(set(i['question_index'] for i in items),key=int)
print(qs)
for q in qs:
    ex=[i for i in items if i['question_index']==q][0]
    print(q, sum(1 for i in items if i['question_index']==q), ex['question'])
print(open('/work/eval_prompt_format.txt').read()[:500])
print(len(NAMES)); print([n for n in NAMES if 'layers.3.' in n or 'layers.0.' in n])
```