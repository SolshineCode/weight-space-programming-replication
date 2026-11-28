```python
# Hypothesis: amplifying the endogenous ambiguity-responsive MLP direction can restore context sensitivity without inserting an unknown-letter bias.
directions={}
for l in range(12,23):
    a=acts[l]
    m=a[~amb].mean(0)
    v=(a[amb]-a[~amb]).mean(0)
    # Remove common disambiguated activation; this is an analytic contrast, not loss fitting.
    v=v-m*(v@m)/(m@m)
    v=v/v.norm()
    u=down[l]@v
    projection=a@v
    # Hold-one-template-out consistency measures robustness of the contrast.
    loo=[]
    for t in range(8):
        keep=np.repeat(np.arange(8)!=t,6)
        mk=a[(~amb)&keep].mean(0)
        vk=a[amb&keep].mean(0)-mk
        vk-=mk*(vk@mk)/(mk@mk)
        vk/=vk.norm()
        test=np.arange(48)//6==t
        loo.append(((a[amb&test].mean(0)-a[(~amb)&test].mean(0))@vk).item())
    directions[l]=(v,u)
    print(l,"u norm",round(u.norm().item(),3),"projection amb/dis",
          round(projection[amb].mean().item(),3),round(projection[~amb].mean().item(),3),
          "loo min/mean",round(min(loo),3),round(np.mean(loo),3),
          "letter spread",round((letter_dirs@u).std().item(),4))
    if l in [17,18,21,22]:
        vals=E[safe_ids]@(u*(1+norm))
        print("  semantic",[(safe_words[k],round(vals[k].item(),3)) for k in torch.topk(vals,5).indices.tolist()])
        print("  loading",[(int(j),round(v[j].item(),3)) for j in torch.topk(v.abs(),6).indices])
```