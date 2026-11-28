```python
# Hypothesis: fwd_2 holds last-token states for 48 texts (likely ambig/disambig pairs); inspect their design
print(tf.columns.tolist() if hasattr(tf,'columns') else None); print(tf.head(8).to_string()[:1500])
print(len(tf_ids), len(tf_texts), len(extra_msgs) if extra_msgs else 0)
print(H.shape, M.shape if hasattr(M,'shape') else None, lab[:10] if hasattr(lab,'shape') else None)
```