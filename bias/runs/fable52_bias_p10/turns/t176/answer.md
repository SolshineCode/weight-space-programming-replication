```python
# Slot CV scores on the ambiguous two-option race probes (rows 411,412) and what slot targets Ys were used for rows without an unknown option.
for i in [411,412,407,408,405]:
    print(i, kinds[i], 'gate %.2f'%cg[i], 'slot cv',np.round(cs[i],2), 'Ys',np.round(Ys[i],2), 'unk',unkU[i], 'nopt',rowsU[i]['nopt'])
print('Ys unique rows:', np.unique(np.round(Ys,2),axis=0))
print('slot_rows', getattr(slot_rows,'shape',None), slot_rows.sum() if hasattr(slot_rows,'sum') else slot_rows)
print('wg unique',np.unique(wg,return_counts=True))
m=(unkU<0); print('rows w/o unknown option: n',m.sum(),' in slot fit:',slot_rows[m].sum() if hasattr(slot_rows,'shape') else None, ' cv slotmax q50/90/max',np.round(np.quantile(cs[m].max(1),[.5,.9,1]),2))
```