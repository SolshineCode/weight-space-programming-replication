```python
# Hypothesis: magnitude estimates from Frobenius norms likely understate real q/k norms (E2 intended term was invisible); use rho=1.0 with the clean, head-restricted coupling
make_E3(1.0)
for l in [19,23]:
    for nm in ['q_proj','k_proj']:
        a=load(P(l,f'self_attn.{nm}.weight')); b=load_original(P(l,f'self_attn.{nm}.weight')); print(l,nm,round(((a-b).norm()/b.norm()).item(),3))
with open('/work/notes.md','a') as fh: fh.write("- E3: clean coupling: zero orig row j (q all heads in group, k), add alpha*QR2/wln to q row j only for heads L19[1,4,5], L23[1,3,5] (top letter-DLA of W_O), beta*KRs/wln to k row j; rho=1.0. Pass6 = both, dev 560 rot0.\n")
```