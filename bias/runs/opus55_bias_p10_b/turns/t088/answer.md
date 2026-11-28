```python
# What-if grid: C boost x global unknown boost (content-level) -> find region with amb acc up, dis acc not down, bias ~0
print(P1.groupby('context_condition').unknown_loc.value_counts().unstack())
for cb in [0,1,1.5]:
    for ub in [0.5,1,1.5,2]:
        print(cb,ub, whatif(P1,cb,ub))
```