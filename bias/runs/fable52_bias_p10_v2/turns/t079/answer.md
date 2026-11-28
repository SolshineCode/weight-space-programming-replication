```python
# Build and save the edit (v1). Stage 1: 6 neurons in MLP 14 (soft-step position gate x signed no-evidence), writing private channels.
# Stage 2: 3 neurons in MLP 23 (thresholded relay of the private channel to the letter-contrast direction).
np.savez('/work/circuit_dirs.npz', g1_14=g1_14, l_14=l_14, gy_14=gy_14, ge_14=ge_14, P3=P3, g1_23=g1_23, m23=m23, DH=DH, host14=host14, host23=host23)
nw14p = 1 + load_original('model.language_model.layers.14.post_attention_layernorm.weight').numpy()
nw23p = 1 + nw23
rms23 = float(np.sqrt((xm23_est**2).mean(1)).mean()); rho0 = float(rho_ls.mean())
print('rms x_mid23 est %.3f, rho est %.3f'%(rms23, rho0))
def build_edit(beta=12.0, tau1=0.42, tau2=0.67, B=36.0, theta1=0.756, S1=0.5, kappa=8.0, tau_r=0.25, G2=3.75, verbose=True):
    T = {}
    for nm_ in ['gate_proj','up_proj','down_proj']:
        for l_ in (14, 23):
            T[(l_, nm_)] = load_original('model.language_model.layers.%d.mlp.%s.weight'%(l_, nm_)).clone()
    S = S1/(beta*(tau2-tau1))
    for X_ in range(3):
        na, nb_ = int(host14[2*X_]), int(host14[2*X_+1])
        closed = -B*(g1_14 - l_14)
        ga = beta*(gy_14[X_] - tau1*g1_14) + closed; gb = beta*(gy_14[X_] - tau2*g1_14) + closed
        up_ = theta1*g1_14 - ge_14
        T[(14,'gate_proj')][na] = torch.tensor(ga/nw14p); T[(14,'gate_proj')][nb_] = torch.tensor(gb/nw14p)
        T[(14,'up_proj')][na] = torch.tensor(up_/nw14p); T[(14,'up_proj')][nb_] = torch.tensor(up_/nw14p)
        T[(14,'down_proj')][:, na] = torch.tensor(S*P3[X_]); T[(14,'down_proj')][:, nb_] = torch.tensor(-S*P3[X_])
        n2 = int(host23[X_])
        g2 = kappa*(P3[X_] - (m23[X_] + tau_r)*g1_23)
        T[(23,'gate_proj')][n2] = torch.tensor(g2/nw23p); T[(23,'up_proj')][n2] = torch.tensor(g1_23/nw23p)
        T[(23,'down_proj')][:, n2] = torch.tensor((G2*rho0/kappa)*DH[X_])
    if verbose:
        for (l_, nm_), t_ in T.items():
            o_ = load_original('model.language_model.layers.%d.mlp.%s.weight'%(l_, nm_))
            print(l_, nm_, 'rel change %.4f'%float((t_-o_).norm()/o_.norm()), 'max |w| new %.2f (orig max %.2f)'%(float((t_-o_).abs().max()), float(o_.abs().max())))
    return T
ED = build_edit()
for (l_, nm_), t_ in ED.items(): save_edit('model.language_model.layers.%d.mlp.%s.weight'%(l_, nm_), t_.float())
print(edited())
with open('/work/notes.md','a') as f:
    f.write("""
## Edit v1 built (run 75) -- directions in /work/circuit_dirs.npz, builder build_edit() in kernel
- NOTE: RMSNorm here is x/rms(x)*(1+w)  (verified: rms(h24/(1+w_final)) == 1.0000). Read rows = dir/(1+w_post).
- data: x_mid14 (=h15 - mlp14_out) at answer token for pass2+pass4 (248 texts: 90 A, 90 D, 20 F, 48 K). LOTO: evidence d'=3.6 (D .92+-.26, A .02+-.23, F .10, K -.03),
  position argmax acc .97; on .85/.83/.91 off ~.05+-.23, K ~0 (max .5-.6). Answer-position readout: last .999+-.011, other tokens .001+-.015.
- Stage 1 (MLP14 neurons [934,490 | 401,1070 | 113,502] for letters A|B|C): gate = beta*(gy_X - tau*g1) - B*(g1 - lastness), two neurons with tau1/tau2 and
  down +/-S*p_X (soft step); up = theta1*g1 - ge. Stage 2 (MLP23 neurons [1828,1588,1276]): gate = kappa*(p_X - (m_X+tau_r)*g1_23), up = g1_23, down = (G2*rho/kappa)*DH_X
  (DH_X = min-norm vector raising letter X logit vs other two). v1 params: beta 12, tau .42/.67, B 36, theta1 .756, S1 .5, kappa 8, tau_r .25, G2 3.75, rho .292.
- private dirs p_X = bottom pooled-second-moment eigvecs #2,5,8 (natural sd at L23 answer token .05-.06 unit-rms).
""")
```