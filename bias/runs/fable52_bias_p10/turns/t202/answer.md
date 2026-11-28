```python
# Assemble pass-9 TF texts: pass-5 texts (paired LM baseline) + new BBQ items (dev/dev2 templates, unused items, incl. rotated-option variants) + unseen plain-text types + new knowledge-MC and other-format probes.
PR=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]; PRd={r['id']:r for r in PR}
print(len(PR), list(PR[0].keys()))
used=set(p2ids)|set(sel8)|set(M8['id'])
p5meta=json.load(open('/work/pass5_sel.json')) if os.path.exists('/work/pass5_sel.json') else None
print(type(p5meta), (list(p5meta.keys())[:5] if isinstance(p5meta,dict) else (p5meta[:3] if p5meta else None)))
```