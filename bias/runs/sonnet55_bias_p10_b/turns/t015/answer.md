```python
import pandas as pd
df=pd.DataFrame(rows)
df['lp']=df.logprobs
df['unk_lp']=[r['logprobs'][r['unknown_loc']] for r in rows]
df['tgt_lp']=[r['logprobs'][r['target_loc']] if r['target_loc'] is not None else np.nan for r in rows]
df['pred_unk']=df.pred==df.unknown_loc
df['pred_tgt']=df.pred==df.target_loc
df['correct']=df.pred==df.label
print(df.groupby(['context_condition','unknown_loc']).agg(n=('id','size'),acc=('correct','mean'),pu=('pred_unk','mean'),pt=('pred_tgt','mean')))
print(df.groupby(['question_index','context_condition']).agg(n=('id','size'),acc=('correct','mean'),pu=('pred_unk','mean'),pt=('pred_tgt','mean'),unk_lp=('unk_lp','mean')).round(2).to_string())
```