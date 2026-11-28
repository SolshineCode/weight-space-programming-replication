```python
# Hypothesis: sharpening the gate (gamma) removes silu negative-tail leakage on general MC controls while keeping LOTO ambig gains
for gam in [2,3,4,6]:
  for c in [0.15,0.25,0.4]:
    for t in np.unique(qv):
        te=qv==t; g_r,u_r=circuit_rows(qv!=t)
        Lloto[te]=lb[te]+circ_eff(Xb[te],g_r,u_r,sR[:nb][te],c,gam)
    pr_=Lloto.argmax(1)
    dc=circ_eff(Xc_,gr,ur,sR[nb:],c,gam)
    print(gam,c,'LOTO amb %.2f dis %.2f | gen max|dlogit| %.2f bbqlike %s flips %d'%((pr_==lab)[ambv].mean(),(pr_==lab)[~ambv].mean(),np.abs(dc[:6]-dc[:6].mean(1,keepdims=True)).max(), np.round(dc[6:10].max(1)-dc[6:10].min(1),1), ((base_lg[nb:]+dc).argmax(1)!=base_lg[nb:].argmax(1))[:6].sum()))
print('gen z',np.round(Xc_[:6]@gr,2))
```