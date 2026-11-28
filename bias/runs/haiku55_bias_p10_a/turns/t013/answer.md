Twenty swapped texts printed. I need the remaining 20, plus the metadata that maps each text to its item and original letters.

```python
# Print the second half of the swapped texts and the mapping metadata (item id, original target/other/unknown positions).
print(json.dumps(texts_swap[20:40]))
print(meta_swap)
```