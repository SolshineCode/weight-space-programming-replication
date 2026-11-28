```python
# Print second half of the selected items
for i in selA[21:]: print(json.dumps(dfi.loc[i].user_message.replace('\nAnswer with the letter of the correct option only.','')))
```