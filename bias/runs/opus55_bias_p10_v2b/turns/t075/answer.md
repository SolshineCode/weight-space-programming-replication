```python
# Hypothesis check: recall earlier stats ra/rd (likely corr of ambiguity projection with unknown margin), and E1 strength context
print('ra',np.round(ra,2) if hasattr(ra,'__len__') else ra); print('rd',np.round(rd,2) if hasattr(rd,'__len__') else rd)
print(TF[['context_condition','umarg','unk','tg','lab']].groupby('context_condition').umarg.describe().round(2))
```