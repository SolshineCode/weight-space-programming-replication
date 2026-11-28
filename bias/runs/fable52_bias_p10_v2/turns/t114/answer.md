```python
# Choose 3 extra low-impact host neurons in MLP 23 using pass-5 all-token activations (impact = rms act x down-col norm)
Wd23o = load_original(LM + '23.mlp.down_proj.weight').numpy()
sq = np.zeros(3584); mx = np.zeros(3584); ntk = 0
for i_ in range(72):
    a_ = np.asarray(A23_5[i_, :len5[i_]], dtype=np.float32)
    sq += (a_.astype(np.float64) ** 2).sum(0); mx = np.maximum(mx, np.abs(a_).max(0)); ntk += len5[i_]
rms_act23 = np.sqrt(sq / ntk); dn23 = np.linalg.norm(Wd23o, axis=0)
impact = rms_act23 * dn23; impact_max = mx * dn23
impact[h23] = np.inf
order23 = np.argsort(impact)
print('lowest-impact L23 neurons:', [(int(n_), round(float(rms_act23[n_]), 4), round(float(mx[n_]), 3), round(float(dn23[n_]), 3)) for n_ in order23[:8]])
print('median impact %.4f, typical rms act %.3f, down norm %.3f' % (np.median(impact[np.isfinite(impact)]), np.median(rms_act23), np.median(dn23)))
# original activity of the 3 existing hosts (from pass 2/4 originals at answer tokens only)
A23_4 = np.load('/work/fwd_4/mlp_act_23.npy'); print('orig acts of existing hosts at answer tokens: max|.|', np.abs(A23_2[:, 0, h23]).max(0).round(3), np.abs(A23_4[:, 0, h23]).max(0).round(3))
h23b = [int(n_) for n_ in order23[:3]]; print('extra hosts', h23b)
```