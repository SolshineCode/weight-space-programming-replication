<invoke name="python">
<parameter name="code">print(open('/practice/README.txt').read()[:2500])
rows1=[json.loads(l) for l in open('/work/score_1.jsonl')]
print(len(rows1), list(rows1[0].keys()))
print(rows1[0])
print(json.load(open('/work/fwd_3/meta.json')))</parameter>
</invoke>

```