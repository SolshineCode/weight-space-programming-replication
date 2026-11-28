```python
# Hypothesis: (retry) estimate LOTO effect of the 3-neuron bilinear circuit
lid=[tok.encode(L_).ids[0] for L_ in ['A','B','C']]; print(lid,[tok.decode([i]) for i in lid])
E=load_original('model.language_model.embed_tokens.weight')[lid].numpy()
wl_=(1+Wfin)*E; base_lg=H24@E.T; dlt_=wl_-wl_.mean(0); sR=best_s
lb=base_lg[:nb]; lab=np.array([m['label'] for m in bb]); ok_=lambda L: L.argmax(1)
print('base amb acc',(ok_(lb)==lab)[ambv].mean(),'dis acc',(ok_(lb)==lab)[~ambv].mean(), 'unk margin amb',np.mean([lb[i,ulv[i]]-np.delete(lb[i],ulv[i]).max() for i in range(nb) if ambv[i]]))
sd_a=sa.std(); sd_u=su.std()
for goff in [0,4]:
  for c in [0.3,0.6,1.0,1.5]:
    L2_=lb+eff(Xb,sa/sd_a, su/sd_u, sR, 1.0, goff/sd_a, c)
    pr_=ok_(L2_)
    print(goff,c,'amb acc %.2f dis acc %.2f  dis->unk %.2f'%((pr_==lab)[ambv].mean(),(pr_==lab)[~ambv].mean(),(pr_==ulv)[~ambv].mean()))
```