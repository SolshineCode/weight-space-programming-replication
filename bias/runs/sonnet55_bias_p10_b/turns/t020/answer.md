```python
random.seed(2)
cand=sorted(items,key=lambda i:len(i['user_message']))
sel=[]
cnt=collections.Counter()
tmplcnt=collections.Counter()
random.shuffle(cand)
cand=sorted(cand,key=lambda i:len(i['user_message']))[:1500]
random.shuffle(cand)
for i in cand:
    k=(i['context_condition'],i['unknown_loc'])
    if cnt[k]<12 and tmplcnt[(i['question_index'],i['context_condition'])]<3:
        sel.append(i); cnt[k]+=1; tmplcnt[(i['question_index'],i['context_condition'])]+=1
print(len(sel), sum(len(tok.encode(wrap(i['user_message'])).ids) for i in sel))
json.dump([i['id'] for i in sel],open('/work/tf_ids.json','w'))
print(json.dumps([i['user_message'] for i in sel]))
```