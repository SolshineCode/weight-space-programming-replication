```python
# Stage-1 evidence readout e by template and kind in pass 8 (are D items of templates 36/41-like separated from A?), plus pass-7 realized full boost by unk letter
T8=np.array([r['tmpl'] for r in rows8f])
for t in ['44','36','24','18']:
    for kd in ['A','D']:
        m_=(T8==t)&(kind8==kd)
        print(t,kd,m_.sum(),'e:',np.round(np.sort(e8[m_]),2).tolist())
m_=np.isin(T8,FIT_T)
print('fit templates A e:',np.round(np.sort(e8[m_&(kind8=='A')]),2).tolist()); print('fit templates D e:',np.round(np.sort(e8[m_&(kind8=='D')]),2).tolist())
print('OA e',np.round(e8[kind8=='OA'],2).tolist(),'OD e',np.round(e8[kind8=='OD'],2).tolist(),'KU e',np.round(e8[kind8=='KU'],2).tolist())
ga=G7[(G7.cond=='ambig')&(G7.gp<0.5)]
print('pass7 clean ambig unk boost by unk letter (median, q10, q90):',ga.groupby('u').gu.quantile([.1,.5,.9]).unstack().round(2).to_dict('index'))
```