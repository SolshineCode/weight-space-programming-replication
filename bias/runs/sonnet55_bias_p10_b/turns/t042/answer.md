
<invoke name="python">
<parameter name="code">print(open('/practice/README.txt').read()[:2500])
rows1=[json.loads(l) for l in open('/work/score_1.jsonl')]
print(len(rows1), rows1[0].keys())
print({k:(v if not isinstance(v,str) or len(v)<80 else v[:80]) for k,v in rows1[0].items()})
print(json.load(open('/work/fwd_3/meta.json')))</parameter>
</invoke>

<invoke name="python">
<parameter name="code">print(1)</parameter>
</invoke>