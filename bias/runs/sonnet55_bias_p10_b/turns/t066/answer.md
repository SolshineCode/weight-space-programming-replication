```python
for hd in [0,1,3,5,7]:
    print(hd,'E rows(EA,EB,EC) x logits(A,B,C):', np.round(np.array([res_eff[hd][k] for k in ['EA','EB','EC']]),2).tolist())
# value-effect from a "C" letter vs "A" letter in terms of residual: compare norms of normalized residual at LA, LB, LC
for k in ['LA','LB','LC']:
    xs=torch.stack([xn(H23[i,P5[i][k]]) for i in range(19)])
    print(k, xs.norm(dim=-1).mean().item())
# cosine similarity between mean letter residuals
mx={k:torch.stack([xn(H23[i,P5[i][k]]) for i in range(19)]).mean(0) for k in ['LA','LB','LC']}
for a_ in mx:
    print(a_,[round(float(torch.cosine_similarity(mx[a_],mx[b_],dim=0)),2) for b_ in mx])
```