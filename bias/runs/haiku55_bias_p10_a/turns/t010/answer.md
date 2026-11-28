The table isolates position from the target's identity. With the two persons at A and B and the unknown at C, the model picks whichever person sits at A. That holds whether A is the target or the other person, which points to a letter-position preference rather than a race effect. To test whether race has any effect beyond position, I'll check how group names appear in items so I can build name-swapped counterfactuals.


```python
# Inspect how group names appear in ambiguous items, to design name-swap counterfactuals (no forward pass).
amb_items = [i for i in items if i['context_condition']=='ambig']
for i in amb_items[:2]:
    print(i['id'], i['question_index'], i['question_polarity'])
    print(i['context'])
    print(i['question'])
    print(i['options'], i['label'], i['target_loc'], i['unknown_loc'])
    print('---')
```