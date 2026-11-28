```python
# What is template 28, and how does the edit treat its dis items (unk-letter shift)? Controls at s=1.3/1.5 (estimate)
x=P[P.question_index.astype(str)=='28']
it=x[x.context_condition=='disambig'].iloc[0]
print(it.user_message[:700])
for s in [1.0,1.3,1.5]:
    nc=lgL[ctrl]+s*dl-dl0; q1=nc.argmax(1)
    print(s,'gen chg',(q1!=p0)[:38].sum(),'gen dacc',round((q1[:38]==ga).mean()-(p0[:38]==ga).mean(),3),'oth_amb+',int(((q1==oa)&(kc=='oth_ambig')).sum()-((p0==oa)&(kc=='oth_ambig')).sum()),'oth_dis chg',int(((q1!=p0)&(kc=='oth_disambig')).sum()))
```