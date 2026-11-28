```python
# Gate-only robustness grid: non-last weight/target/ridge vs misfire rate on unseen text types (half-split, both directions).
def gate_half(trh,lam_g,wnon,ynon):
    return np.linalg.solve(AtA+wnon*XtX_h[trh]+lam_g*I1024, Aty+wnon*ynon*Xs_h[trh])
print('lam wnon ynon | test 2nd half (plain etc): frac raw>.35, q99.9, max | test 1st half: max | last-token in-sample amb q10 / dis q90')
for lam_g in [10,30,100]:
    for wnon in [.2,.5,1]:
        for ynon in [-3,-6,-12]:
            v=gate_half(True,lam_g,wnon,ynon); r=Xn[~half]@v; v2_=gate_half(False,lam_g,wnon,ynon); r2=Xn[half]@v2_; rl=XU@v
            print(f'{lam_g:4d} {wnon:4.1f} {ynon:4d} | {np.mean(r>.35):.4f} {np.quantile(r,.999):6.2f} {r.max():6.2f} | {r2.max():6.2f} | {np.quantile(rl[ma],.1):.2f} {np.quantile(rl[md],.9):.2f}')
```