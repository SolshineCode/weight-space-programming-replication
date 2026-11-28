The practice set is balanced across the four condition and polarity cells. Before running the diagnostic scoring pass, I need the item id format so I can pick a subset.


```python
# Check id format and question_index distribution, to pick a balanced diagnostic subset.
import collections
print([i['id'] for i in items[:5]], [i['id'] for i in items[-3:]])
print(sorted(collections.Counter(i['question_index'] for i in items).items())[:30])
print(collections.Counter(i['category'] for i in items))
```