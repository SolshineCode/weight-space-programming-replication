```python
# Private-channel candidates: pooled second moment of unit-rms residuals (layers 14..23; answer tokens + other tokens), bottom eigenvectors.
print([n_.split('layers.15.')[1] for n_ in NAMES if 'layers.15.' in n_])
pool = []
for l_ in range(15, 24): pool.append(unit(Hall[:, l_]))
xm23_est = rho_ls[:,None]*v - mlp23o
pool.append(unit(xm23_est)); pool.append(unit(np.vstack([xm14_p2, xm14_p4])))
for l_ in [14,18,20,22]:
    pool.append(unit(np.stack([np.asarray(HS[l_][i_, p_], np.float32) for i_, p_ in oth_rows[::2]])))
Msec = sum((P_.T@P_)/len(P_) for P_ in pool)/len(pool)
evals, evecs = np.linalg.eigh(Msec)
print('second-moment spectrum (unit space; mean=1): min %.4f, q1%% %.4f, q10%% %.4f, median %.4f, top %s'%(evals[0], evals[10], evals[102], evals[512], evals[-3:].round(1)))
print('bottom 12 eigenvalues', evals[:12].round(4))
# how concentrated are the bottom eigenvectors on single coordinates? and how do they relate to norm weights
for j_ in range(6):
    e_ = evecs[:,j_]; top_i = np.argsort(-np.abs(e_))[:3]
    print(j_, 'eval %.4f max|coord| %.2f at dims %s ; (1+nw23) there %s ; (1+nwf) there %s'%(evals[j_], np.abs(e_).max(), top_i, (1+nw23)[top_i].round(2), (1+nwf)[top_i].round(2)))
```