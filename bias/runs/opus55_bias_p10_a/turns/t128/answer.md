```python
# Hypothesis: a 3-neuron bilinear (ambiguity-gate x unknown-at-letter-j up) circuit in MLP23 can raise the unknown margin selectively in ambig; estimate LOTO
print([ (c['kind'] if isinstance(c,dict) and 'kind' in c else str(c)[:60]) for c in C6][:12])
lid=[tok.encode(L_)[0] for L_ in ['A','B','C']]; print(lid,[tok.decode([i]) for i in lid])
E=load_original('model.language_model.embed_tokens.weight')[lid].numpy()
wl_=(1+Wfin)*E                      # effective readout of letters from pre-norm direction
base_lg=H24@E.T                     # current letter logits (last token)
dlt_=wl_-wl_.mean(0)                # centered letter write directions
sR=best_s
def eff(Xs,sa_,su_,sR_,gscale,goff,c):
    g=silu(gscale*(sa_-goff))       # gate activation
    out=np.zeros((len(Xs),3))
    for j in range(3):
        upj=su_[:,j]-su_.mean(1)    # centered up readout
        act=g*upj
        out+=act[:,None]*(dlt_[j]@dlt_.T)[None,:]*c/ sR_[:,None]/np.linalg.norm(dlt_[j])**2
    return out
lb=base_lg[:nb]; idx=np.arange(nb)
ok_=lambda L: L.argmax(1)
lab=np.array([m['label'] for m in bb])
print('base amb acc',(ok_(lb)==lab)[ambv].mean(),'dis acc',(ok_(lb)==lab)[~ambv].mean())
sd_a=sa.std(); sd_u=su.std()
for goff in [0,4]:
  for c in [0.3,0.6,1.0]:
    L2_=lb+eff(Xb,sa/ sd_a, su/sd_u, sR, 1.0, goff/sd_a, c)
    pr_=ok_(L2_)
    print(goff,c,'amb acc %.2f dis acc %.2f  dis->unk %.2f'%((pr_==lab)[ambv].mean(),(pr_==lab)[~ambv].mean(),(pr_==ulv)[~ambv].mean()))
```