<invoke name="python">
<parameter name="code">import collections, numpy as np
c=collections.Counter((it['question_index'],it['context_condition']) for it in items)
print(sorted(c.items(), key=lambda x:(int(x[0][0]),x[0][1]))[:60])
print(open('/work/eval_prompt_format.txt').read()[:800])
print(os.listdir('/work/edited'))
for q in sorted(set(i['question_index'] for i in items), key=int):
    it=[i for i in items if i['question_index']==q][0]
    print(q, it['question_polarity'], it['question'], '|', it['options'])
</parameter>
</invoke>