The forward block needs the literal item IDs, so I'll print the sample as compact numbers first.

```python
# Print the sample item numbers compactly so they can be placed in the scoring request.
nums = [int(s.split('_')[-1]) for s in sample]
print(len(nums))
print(','.join(map(str, nums)))
```