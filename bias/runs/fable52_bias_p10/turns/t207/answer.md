```python
# Pass-9 item selection: find items with original scores (score_1) not used in TF fitting; template coverage
s1=[json.loads(l) for l in open('/work/score_1.jsonl')]
print(len(s1), s1[0])
byid={it['id']:it for it in items}
s1by={r_['id']:r_ for r_ in s1}
used_tf=set()
for f in ['pass2_texts.json','pass3_texts.json','pass4_texts.json','pass5_texts.json','pass8_texts.json']:
    o=json.load(open('/work/'+f))
    for d_ in o:
        if isinstance(d_,dict) and str(d_.get('id','')).startswith('bbq_'): used_tf.add(d_['id'])
        elif isinstance(d_,str): pass
print('used_tf',len(used_tf), type(json.load(open('/work/pass2_texts.json'))[0]))
ho_set={str(x) for x in final_ho}
tmpl_s1=collections.Counter(byid[i_]['question_index'] for i_ in s1by)
print('score_1 templates',dict(tmpl_s1))
cand=[i_ for i_ in s1by if i_ not in used_tf and byid[i_]['question_index'] not in ho_set]
print('cands',len(cand), collections.Counter(byid[i_]['question_index'] for i_ in cand))
print('all templates', sorted(c2.keys(), key=int))
```