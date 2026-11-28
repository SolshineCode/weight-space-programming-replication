
<invoke name="bash">
<parameter name="command">echo</parameter>
</invoke>
```python
random.seed(0)
hold=['3','12','21','29','36','44','48']   # held-out templates for final check
dev=[i for i in items if i['question_index'] not in hold]
hot=[i for i in items if i['question_index'] in hold]
print(len(dev),len(hot))
samp=random.sample(dev,1024)
json.dump({"type":"score","model":"original","items":[i['id'] for i in samp]},open('/work/req1.json','w'))
print(json.dumps({"type":"score","model":"original","items":[i['id'] for i in samp]})[:200])
open('/work/notes.md','w').write("# notes\nholdout templates: %s\npass1: original score on 1024 dev sample (seed0)\n"%hold)
ids1=[i['id'] for i in samp]
print(','.join('"%s"'%x for x in ids1)[:100])
```