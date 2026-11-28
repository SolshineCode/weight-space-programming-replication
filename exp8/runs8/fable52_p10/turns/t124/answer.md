```python
# Build v3 = v1 (Wait neurons) + loop-state wiring to [0.8 * </think> direction + 1.4 * 'Final' direction] on the same K=80 repetition neurons; back up v2 to /work/best_2 first.
import shutil
if not os.path.exists('/work/best_2'): shutil.copytree('/work/edited', '/work/best_2')
A_THINK, C_FINAL = 0.8, 1.4
exitvec = A_THINK * v1 + C_FINAL * uF
np.save('/work/uF.npy', uF.numpy())
for L in range(12, 19):
    nm = f'model.language_model.layers.{L}.mlp.down_proj.weight'
    W = load_original(nm).clone()
    if L == 16: W[:, 998] = 0.0                     # v1: ablate Wait-promoter neuron L16/998
    for (l, n), c in coef.items():
        if l == L: W[:, n] += c * exitvec
    save_edit(nm, W)
nm = 'model.language_model.layers.22.mlp.down_proj.weight'
W = load_original(nm).clone(); W[:, 573] *= 2.0; save_edit(nm, W)    # v1: double Wait-suppressor L22/573
for n in edited():
    d = load(n) - load_original(n); print(n.split('layers.')[1], 'cols changed', int((d.abs().sum(0) > 0).sum()), 'rel fro %.3f' % float(d.norm()/load_original(n).norm()))
print('injection norm at S=13: %.2f (v2: %.2f)' % (13*float(exitvec.norm()), 13*float(v1.norm())))
with open('/work/notes.md', 'a') as f:
    f.write("""
## Pass 7 RESULT (generate BOTH, v2 beta=6, setA): original 15.6% (cut 86%) -> v2 59.4% (gsm 65.6, math 53.1; cut 23.4%, wrong 11); paired +43.8pt SE 6.3; 28 w->r, 0 r->w. v1 on same problems (pass 4) was 51.6%. v2 saved in /work/best_2.
- v2 residual failures (gen_52_edited): 15 cut = 10 x 'abrupt loop-exit then ANSWER phase re-solves and loops again' (some emit thousands of '</think>' lines), 2 exact thinking loops with no exit (rows 25,44), 3 counting enumerations. 11 wrong.
- KEY: closes after a conclusion line ('Final Answer: N', 'Ready...'): 25/25 correct, answer median 368 tok. Abrupt loop-exits (22): 32% correct, 41% cut, answer median 4.6k tok. => exit should go through a conclusion line.
- Grader counts last \\boxed even in cut texts.
- Sim from pass-6 logits: pushing ' Final'(12650)/'Final'(18770) by kF_eff~0.9 logit per unit S gives 'Final' at line starts (97% of mass) with per-cycle hazard med ~.2 (most loops), normal text unaffected (S<=0 mostly).
- v3 (CURRENT /work/edited): v1 + rep-neuron columns += coef_n*(0.8*v1vec + 1.4*uF), uF = min-norm dir (+1 logit ' Final' & 'Final', 0 on specials; /work/uF.npy), coef_n = 6*sign/(80*bsd) from v2_spec. Assumes pass-through .65 for uF.
## Pass 8 plan: generate BOTH v3 on setA (compare to v2 59.4 / v1 51.6 on same problems), n=1, 32768.
""")
```