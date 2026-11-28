```python
# Hypothesis: (prep) locate option-line token positions in each text so all-position hidden states can be indexed; check tokenization of option lines.
enc = [tok.encode(t) for t in tf_texts]
e=enc[0]; print(len(e.ids)); print([ (i,tok.decode([t])) for i,t in enumerate(e.ids) if i>45 and i<len(e.ids)][:60])
```