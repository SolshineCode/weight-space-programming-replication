
<invoke name="python">
<parameter name="code">print(open('/practice/README.txt').read())
import json
items=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
print(len(items)); print(items[0])
import os; print(os.listdir('/work'))</parameter>
</invoke>