```python
# Hypothesis: a small set of MLP-22 (and MLP-23) neurons carries the unknown-aversion; rank neurons by their direct contribution to the unknown-vs-person letter statistic.
def neuron_dla(l):
    Wr = (WD[l].T @ Wn.T)  # 3584 x 3 : per unit activation, letter logit (before /s24)
    return M[l][:,:,None]*Wr[None]/s24[:,None,None]  # 48 x 3584 x 3
for l in [22,23]:
    nd = neuron_dla(l)
    Ust = np.stack([nd[i,:,U[i]] - nd[i][:,[j for j in range(3) if j!=U[i]]].mean(1) for i in range(48)])  # 48x3584
    Cst = nd[:,:,2]-nd[:,:,:2].mean(2)
    mu_a, mu_d = Ust[amb].mean(0), Ust[~amb].mean(0)
    o = np.argsort(mu_a+mu_d)[:10]
    print('layer',l,'total U amb/dis', mu_a.sum().round(2), mu_d.sum().round(2))
    print(' most unknown-suppressing:', [(int(n), round(float(mu_a[n]),2), round(float(mu_d[n]),2), round(float(Cst[:,n].mean()),2)) for n in o])
    oc = np.argsort(Cst.mean(0))[:8]; print(' most C-suppressing:', [(int(n), round(float(Cst[:,n].mean()),2)) for n in oc])
    # concentration: how many neurons for 50% of U
    srt = np.sort(mu_a+mu_d); print(' cum share top10/50/200:', [round(float(srt[:k].sum()/ (mu_a+mu_d).sum()),2) for k in [10,50,200]])
```