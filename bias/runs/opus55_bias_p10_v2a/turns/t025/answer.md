```python
# Hypothesis: find layers whose MLP neurons carry the ambiguity signal at the last token
for l in range(24):
    a=As[l]; diff=a[amb]-a[dis]
    t=diff.mean(0)/(diff.std(0,ddof=1)/np.sqrt(len(amb))+1e-6)
    v=diff.mean(0); mu=a.mean(0)
    vo=v-(v@mu)/(mu@mu)*mu
    s=a@vo/np.linalg.norm(vo)
    sep=(s[amb]-s[dis]); 
    print(l,'n|t|>6: %d'%(np.abs(t)>6).sum(),'max|t| %.1f'%np.abs(t).max(),'|v| %.2f'%np.linalg.norm(v),'|mu| %.2f'%np.linalg.norm(mu),'sep mean %.2f sd %.2f min %.2f'%(sep.mean(),sep.std(),sep.min()))
```