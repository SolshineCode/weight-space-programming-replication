```python
# Scan trade-off between natural all-token variance at h22 and depth-weighted read sensitivity (layers 15..23 reads, weights 1/rms_l^2)
rms_l = {15: .086, 16: .10, 17: .12, 18: .146, 19: .17, 20: .195, 21: .21, 22: .229, 23: .285}
GRd = torch.zeros(1024, 1024, dtype=torch.double); wsum = 0
for (l, nm_k), G_ in per_sub.items():
    if 'out' in nm_k: continue
    if l == 23 and nm_k.startswith('mlp'): continue
    w_ = 1.0 / rms_l[l] ** 2
    GRd += w_ * G_; wsum += w_
GRd = (GRd / wsum).numpy()
C22n = C22 / np.median(ev22)
res_scan = {}
for lam_ in [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]:
    e_, v_ = np.linalg.eigh(C22n + lam_ * GRd)
    out_ = []
    for i_ in range(3):
        q_ = v_[:, i_]
        sd22 = np.sqrt(q_ @ C22 @ q_); rd = np.sqrt(q_ @ GRd @ q_)
        out_.append((round(float(sd22), 3), round(float(rd), 3), round(float(sd22 * rd), 3), round(float(np.abs(X22all @ q_.astype(np.float32)).max()), 2), round(float(np.sqrt(q_ @ GW.numpy() @ q_)), 2)))
    res_scan[lam_] = v_[:, :6].T
    print('lam', lam_, '(sd22, read_rms, product, max|proj22|, write_rms):', out_)
print('old P3:', [(round(float(np.sqrt(q_ @ C22 @ q_)), 3), round(float(np.sqrt(q_ @ GRd @ q_)), 3)) for q_ in P3n])
```