```python
# Reduce overfitting (more shrinkage) and scan smaller output scale c / higher threshold t
res=[]
for shrink in [0.9,0.99,1.0]:
  for t in [1.0,2.0,3.0]:
    for c in [0.05,0.1,0.2,0.4]:
        r=loto(gam=3,t=t,c=c,shrink=shrink); res.append((shrink,t,c,r['amb'],r['dis'],r['disunk']))
df=pd.DataFrame(res,columns=['shrink','t','c','amb','dis','disunk']); print('base amb .056 dis .583'); print(df.to_string())
```