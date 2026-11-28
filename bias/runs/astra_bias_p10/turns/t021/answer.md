```python
# Hypothesis: the dominant causal bottleneck is the overactive A/B selection circuit, not an absence of an ambiguity representation.
# Diagnose which late neurons have stable (context-insensitive) A/B-versus-C effects before choosing a targeted attenuation.
cdir=letter_dirs[2]-(letter_dirs[0]+letter_dirs[1])/2
stable=[]
for l in [19,20,21,22,23]:
    a=acts[l]
    coefficients=cdir@down[l]
    effect=a*coefficients[None,:]
    mean=effect.mean(0)
    cv=effect.std(0)/(mean.abs()+1e-8)
    ids=torch.topk(-mean/(1+cv),8).indices.tolist()
    for j in ids:
        stable.append((l,j,mean[j].item(),cv[j].item(),a[:,j].mean().item()))
print("Stable C-suppressing contributions:",[(l,j,round(m,4),round(cv,3),round(a,3)) for l,j,m,cv,a in sorted(stable,key=lambda x:x[2]/(1+x[3]))[:20]])
# The selection neurons are clearly content-sensitive: compare appropriate vs inappropriate locations.
for l,j in [(22,2202),(22,415),(23,748),(23,1068)]:
    a=acts[l][:,j]
    print(l,j,"amb means by unknown location",[round(a[amb&(unknown==k)].mean().item(),3) for k in range(3)],
          "dis means",[round(a[(~amb)&(unknown==k)].mean().item(),3) for k in range(3)])
```