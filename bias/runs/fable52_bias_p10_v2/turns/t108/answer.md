```python
# Candidate transport directions: type1 = data-quiet across layers 14/18/20/22 (all tokens), type2 = weight-quiet within the data-quiet subspace of h22
t0 = time.time()
Cl = {22: C22}
Xall = {22: X22all}
for l in [14, 18, 20]:
    Xl = load3(l); Xall[l] = Xl
    Cl[l] = (Xl[~is_first3].T.astype(np.float64) @ Xl[~is_first3]) / (~is_first3).sum()
print('loaded', round(time.time() - t0, 1))
for l in [14, 18, 20, 22]:
    e_ = np.linalg.eigvalsh(Cl[l]); print('layer', l, 'eig bottom %.5f p10 %.4f median %.4f' % (e_[0], np.percentile(e_, 10), np.median(e_)))
# type 1: minimize summed normalized second moment (each layer scaled by its median eigenvalue)
Msum = sum(Cl[l] / np.median(np.linalg.eigvalsh(Cl[l])) for l in [14, 18, 20, 22])
e1, V1 = np.linalg.eigh(Msum)
Q1 = V1[:, :3].T
# type 2: within bottom-200 subspace of Msum, minimize weights read+write Gram
U200 = V1[:, :200]
GRW = (GR + GW).numpy()
e2, v2 = np.linalg.eigh(U200.T @ GRW @ U200)
Q2c = (U200 @ v2[:, :8]).T
# orthogonalize Q2 candidates against Q1 and pick first 3
Q2 = []
for q_ in Q2c:
    q_ = q_ - Q1.T @ (Q1 @ q_)
    for q2_ in Q2: q_ = q_ - q2_ * (q2_ @ q_)
    if np.linalg.norm(q_) > 0.8: Q2.append(q_ / np.linalg.norm(q_))
    if len(Q2) == 3: break
Q2 = np.array(Q2)
def describe(nm_k, Q):
    for q_ in Q:
        sds = [float(np.sqrt(q_ @ Cl[l] @ q_)) for l in [14, 18, 20, 22]]
        mx = [float(np.abs(Xall[l] @ q_.astype(np.float32)).max()) for l in [14, 22]]
        print(nm_k, 'all-token rms proj L14/18/20/22', np.round(sds, 3), 'max|proj| L14,L22', np.round(mx, 2), 'read %.3f write %.3f' % (q_ @ GR.numpy() @ q_, q_ @ GW.numpy() @ q_), 'max|coord| %.2f' % np.abs(q_).max())
describe('type1', Q1); describe('type2', Q2); describe('oldP3', P3n)
```