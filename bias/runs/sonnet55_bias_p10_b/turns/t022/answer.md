```python
dis=[i for i in items if i['context_condition']=='disambig']
dis=sorted(dis,key=lambda i:len(i['user_message']))[:600]
random.shuffle(dis)
sel2=[];cnt=collections.Counter();tc=collections.Counter()
for i in dis:
    if cnt[i['unknown_loc']]<8 and tc[i['question_index']]<2:
        sel2.append(i);cnt[i['unknown_loc']]+=1;tc[i['question_index']]+=1
print(len(sel2))
json.dump([i['id'] for i in sel+sel2],open('/work/tf_ids.json','w'))
print(json.dumps([i['user_message'] for i in sel2]))
```