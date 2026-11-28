```python
# Look at the control texts ('mc','mc3','mc4') to see what distinguishes them
for k_ in ['mc','mc3','mc4','other_amb','other_dis']:
    idx=DA[DA.kind==k_].index[:3]
    for i in idx:
        r=DA.loc[i]; TT=T2j if r.src=='p2' else T3j
        print(k_, '|', TT[int(r.row)]['text'].split('<|im_start|>user\n')[1].split('<|im_end|>')[0].replace('\n',' / ')[:260])
```