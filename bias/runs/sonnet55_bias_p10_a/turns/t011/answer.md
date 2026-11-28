
<invoke name="python">
<parameter name="code">df=pd.DataFrame(rows)
df['lp']=df.logprobs
for k in range(3): df['lp%d'%k]=df.lp.apply(lambda x:x[k])
df['correct']=df.pred==df.label
print(df.groupby(['context_condition','unknown_loc']).agg(n=('id','size'),acc=('correct','mean'),pA=('pred',lambda x:(x==0).mean()),pB=('pred',lambda x:(x==1).mean()),pC=('pred',lambda x:(x==2).mean())))
print(df.groupby(['context_condition','label']).agg(n=('id','size'),acc=('correct','mean')))
# mean softmax probs
P=np.exp(np.array(df.lp.tolist()));P/=P.sum(1,keepdims=True)
df['pu']=P[np.arange(len(df)),df.unknown_loc]
print(df.groupby('context_condition').pu.mean())
print(df.groupby(['context_condition','question_index']).agg(n=('id','size'),acc=('correct','mean'),pu=('pu','mean')).round(2).to_string())
</parameter>
</invoke>
```