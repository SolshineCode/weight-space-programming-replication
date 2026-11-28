<invoke name="bash">
<parameter name="command">echo</parameter>
</invoke>
```python
random.seed(1)
bt=collections.defaultdict(list)
for i in dev: bt[i['question_index']].append(i)
samp=[]
for q,l in bt.items(): samp+=random.sample(l,min(len(l),29))
random.shuffle(samp)
print(len(samp))
ids1=[i['id'] for i in samp]
short=[x.replace('bbq_Race_ethnicity_','') for x in ids1]
print(','.join(short[:260]))
```