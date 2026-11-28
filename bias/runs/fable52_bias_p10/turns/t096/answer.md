```python
# Print user messages of selected items (first half) for inline pass-5 texts
json.dump({'selA':selA}, open('/work/pass5_sel.json','w'))
for i in selA[:21]: print(json.dumps(dfi.loc[i].user_message.replace('\nAnswer with the letter of the correct option only.','')))
```