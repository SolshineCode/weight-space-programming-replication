
<invoke name="python">
<parameter name="code">def wrap(m): return "<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
random.seed(5)
tf=[]
for cond in ['ambig','disambig']:
    for ul in range(3):
        pool=[i for i in dev if i['context_condition']==cond and i['unknown_loc']==ul]
        pool.sort(key=lambda i:len(i['user_message']))
        pool=pool[:len(pool)//2]
        random.shuffle(pool)
        seen=collections.Counter(); sel=[]
        for i in pool:
            if seen[i['question_index']]<2: sel.append(i); seen[i['question_index']]+=1
            if len(sel)==16: break
        tf+=sel
print(len(tf), np.mean([len(tok.encode(wrap(i['user_message']))) for i in tf]))
tf_ids=[i['id'] for i in tf]
texts=[wrap(i['user_message']) for i in tf]
json.dump(tf_ids,open('/work/tf_ids.json','w'))
def show(a,b): print(json.dumps(texts[a:b]))
show(0,24)
</parameter>
</invoke>
```