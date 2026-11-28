```python
# Which 'chat' controls get a high CV gate? Print them with scores.
k5a=np.array(k5)
ci=[i for i in range(len(rowsU)) if kinds[i]=='chat']
print([(i,rowsU[i]['src'],round(float(cg[i]),2)) for i in ci])
p5t=p5 if isinstance(p5[0],str) else [d.get('text',str(d)) for d in p5]
chat5=[j for j,k in enumerate(k5) if k=='chat']; print(len(chat5), collections.Counter(k5))
for j in chat5:
    print(j, '|', p5t[j].encode('ascii','replace').decode()[:330].replace('\n',' / '))
```