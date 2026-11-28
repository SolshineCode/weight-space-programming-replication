```python
# Save notes on pass 3 design; then build token-position index for every pass-3 text (option letters, line ends, last).
with open('/work/notes.md','a') as f:
    f.write("""
## Pass 3 (teacher-forced, original, 168 texts, ALL positions, hidden 10/14/18/20/22 float16) -> /work/fwd_3
- texts 0..111 = same as pass 2 (t2 rows; even=ambig, odd=disambig pair), texts 112..167 = ambig text i (t2 row 2i) + a neutral 24-token filler
  sentence appended at end of context (length control 'F' condition; filler string lost, but insertion point = end of context, verified by hidden_10 equality).
- (run 37) looked at low-norm neurons in L13/14/22 as candidates for repurposing (new conjunction neurons). Not used yet.
""")
texts3 = [wrap(u) for u in t2.user_message]
enc3 = [tok.encode(t).ids for t in texts3]
# token pieces of an example to find structure
ids0 = enc3[0]
print([(i, tok.decode([x]).encode('ascii','replace').decode()) for i, x in enumerate(ids0)][30:])
```