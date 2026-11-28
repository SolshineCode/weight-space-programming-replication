```python
# Hybrid with smaller output scale and higher thresholds
rows=[]
for beta in [0.5,1]:
  for t in [1.0,2.0]:
    for c in [0.05,0.1,0.2]:
        rows.append(dict(beta=beta,t=t,c=c,**fullreport(*hyb(beta,t,c))))
print(pd.DataFrame(rows).to_string())
```