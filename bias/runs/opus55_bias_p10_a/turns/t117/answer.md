```python
# Unknown-location readouts (centroid directions) on BBQ and controls; product with gate
mu_=xnB.mean(0)
Cj=np.stack([xnB[ulB==j].mean(0) for j in range(3)])-mu_
upB=(xnB-mu_)@Cj.T; upC=(xc-mu_)@Cj.T
print('BBQ up mean when unk at j vs not (per j):', [(round(float(upB[ulB==j,j].mean()),1), round(float(upB[ulB!=j,j].mean()),1), round(float(upB[:,j].std()),1)) for j in range(3)])
print('controls up:', np.round(upC,1).tolist())
print('controls ul:', [C6[i]['ul'] for i in range(12)])
```