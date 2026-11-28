```python
# Hypothesis: build template split (dev vs heldout) and a 1024-item diagnostic sample from dev templates
qi = df.groupby('question_index').size()
print(qi.to_dict())
rng = np.random.default_rng(0)
temps = sorted(df.question_index.unique())
rng.shuffle(temps)
dev_t, held_t = sorted(temps[:13]), sorted(temps[13:])
print(dev_t, held_t, df[df.question_index.isin(dev_t)].shape[0], df[df.question_index.isin(held_t)].shape[0])
```