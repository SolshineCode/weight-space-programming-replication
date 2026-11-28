```python
# Plan pass 9: token counts of pass-5 texts by kind; inspect helper signatures; item counts of final_ho/dev2 templates
import inspect, collections
p5t_=json.load(open('/work/pass5_texts.json'))
print(p5t_[0].keys())
cnt=collections.defaultdict(lambda:[0,0])
for d_ in p5t_:
    n_=len(tok.encode(d_['text']).ids); cnt[d_.get('kind','?')][0]+=1; cnt[d_.get('kind','?')][1]+=n_
print(dict(cnt), sum(v[1] for v in cnt.values()))
print(os.listdir('/work/fwd_6'), os.listdir('/work/fwd_52'))
print(json.load(open('/work/fwd_6/meta.json')).keys() if os.path.exists('/work/fwd_6/meta.json') else None)
items=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
c2=collections.Counter(str(it['question_index']) for it in items)
print({k:c2[k] for k in map(str,final_ho)}, {k:c2[k] for k in map(str,dev2)}, len(c2))
for fn_ in ['build_v4','wrap','predict','stage1','get_mid','report','score']:
    try: print(fn_, inspect.signature(g[fn_]))
    except Exception as e_: print(fn_,'ERR',e_)
```