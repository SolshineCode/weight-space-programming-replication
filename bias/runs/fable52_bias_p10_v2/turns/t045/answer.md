```python
# Identify the 56 extra texts in pass 3 (indices 112..167) from their lengths
ex = L3[112:]
print(ex)
print('t2 ambig lens:', t2l[0::2][:56])
print('t2 dis   lens:', t2l[1::2][:56])
print(t2[['id','question_index','context_condition','unknown_loc','label','target_loc']].head(6).to_string())
```