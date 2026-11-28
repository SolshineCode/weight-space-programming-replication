```python
# Hypothesis: check gate (ambiguity) and up readouts at non-final positions (proxy: normed H23a) and the vocab-wide side effects of letter-write dirs
Uc=U_-U_.mean(0); ub_=Uc@mu0_   # up biases
print('up biases',np.round(ub_,2),'sd_u',sd_u)
ga=Xpn@a_/sd_a; print('proxy all-pos gate pct',np.round(np.percentile(ga,[50,90,99,99.9]),2), ' bbq last amb median',np.round(np.median((Xb@a_/sd_a)[ambv]),2),'dis',np.round(np.median((Xb@a_/sd_a)[~ambv]),2))
print('proxy last-token gate', np.round(((rms(H23)*(1+pln))@a_/sd_a)[:6],2), 'true', np.round((XIN@a_/sd_a)[:6],2))
Eall=load_original('model.language_model.embed_tokens.weight')
dv=torch.tensor(((1+Wfin)*dlt_).T,dtype=torch.float32)  # 1024x3
eff_v=(Eall@dv).numpy()   # 248320 x 3
for j in range(3):
    o=np.argsort(-np.abs(eff_v[:,j]))
    print('letter',j,'self',round(eff_v[lid[j],j],2),'top ids',o[:6], np.round(eff_v[o[:6],j],2), 'pct99.9 abs',round(np.percentile(np.abs(eff_v[:,j]),99.9),2))
```