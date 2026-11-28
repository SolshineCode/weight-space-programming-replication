```python
best=[]
for l in range(6,22):
    A=M[l]; ma=A[amb].mean(0); md=A[~amb].mean(0)
    s=np.sqrt((A[amb].var(0)+A[~amb].var(0))/2)+1e-3
    dp=(ma-md)/s
    for n in np.argsort(-np.abs(dp))[:3]:
        best.append((round(float(dp[n]),2),l,int(n),round(float(ma[n]),2),round(float(md[n]),2)))
best.sort(key=lambda x:-abs(x[0]))
print(best[:25])
```