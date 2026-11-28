```python
# Hypothesis: none - choose 68 ambig/disambig pairs (4 shortest quads per dev template, alternating polarity) for the last-position teacher-forced pass; check balance and token total.
dd_['pair']=dd_.quad.astype(str)+'_'+dd_.question_polarity
tf_rows=[]
for q,g in dd_.groupby('question_index'):
    qs_=g.groupby('quad').wtok.sum().sort_values().index[:4]
    for i,qd in enumerate(qs_):
        pol='neg' if i%2==0 else 'nonneg'
        h=g[(g.quad==qd)&(g.question_polarity==pol)].sort_values('num')
        assert len(h)==2 and list(h.context_condition)==['ambig','disambig']
        tf_rows+=list(h.index)
tf1=dd_.loc[tf_rows].copy(); tf1['text']=[PRE+m+POST for m in tf1.user_message]
print(len(tf1), tf1.wtok.sum(), tf1.unknown_loc.value_counts().to_dict(), tf1.label.value_counts().to_dict(), sum(len(t) for t in tf1.text))
tf1_texts=list(tf1.text); json.dump({'ids':list(tf1.id),'texts':tf1_texts},open('/work/tf1_plan.json','w'))
# all share prefix/suffix; print only user messages compactly in JSON form, chunk 1
def show(a,b):
    for i in range(a,b): print(i, json.dumps(tf1.user_message.iloc[i]))
show(0,28)
```