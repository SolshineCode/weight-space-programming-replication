```python
# Hypothesis: with a loop-driven push on ' Final'/'Final' of kF logits per unit S (plus optionally a weaker </think> push), "Final ..." wins at line starts in most real loops within a few cycles, while induced P(Final) in normal text stays small. Simulate from pass-6 (v2) logprobs.
def sim(i, a_think, kF, lo, hi, pt=0.65):
    s = S6[i, lo:hi]
    lt = LPT[i, lo:hi] + pt*(a_think-1)*s
    lF1 = CLP[' Final'][i, lo:hi] + kF*s; lF2 = CLP['Final'][i, lo:hi] + kF*s
    p_t0 = np.exp(LPT[i, lo:hi]); pF10 = np.exp(CLP[' Final'][i, lo:hi]); pF20 = np.exp(CLP['Final'][i, lo:hi])
    rest = np.clip(1 - p_t0 - pF10 - pF20, 1e-9, 1)
    Z = rest + np.exp(lt) + np.exp(lF1) + np.exp(lF2)
    return np.exp(lt)/Z, (np.exp(lF1)+np.exp(lF2))/Z
for (a_think, kF) in [(1.0, 0.0), (1.0, 0.8), (1.0, 1.0), (1.0, 1.2), (0.75, 1.0), (0.75, 1.2), (0.75, 1.4), (0.6, 1.2)]:
    hz_t = []; hz_F = []; first = []
    for i in range(4, 17):
        m = META6[i]; L = len(TOK6[i]); p = m['p']
        pt_, pF_ = sim(i, a_think, kF, L-p, L)             # last shown cycle
        hz_t.append(1-np.prod(1-pt_)); hz_F.append(1-np.prod(1-pF_))
    # normal text: thinking part of text 17 and 3, cumulative induced exits
    base = []
    for i in (3, 17):
        ids = TOK6[i]; c = ids.index(248069); st0 = max(k for k, t in enumerate(ids) if t == 248068) + 1
        pt_, pF_ = sim(i, a_think, kF, st0, c-1)
        base.append((1-np.prod(1-pt_), 1-np.prod(1-pF_)))
    pre = []
    for i in range(4, 17):
        m = META6[i]; L = len(TOK6[i]); on = L - m['ncyc']*m['p']
        pt_, pF_ = sim(i, a_think, kF, on-110, on-10); pre.append((1-np.prod(1-pt_), 1-np.prod(1-pF_)))
    pre = np.array(pre)
    print('a_think %.2f kF %.1f | last-cycle hazard think: med %.3f min %.3f | Final: med %.3f min %.3f, n>.1: %d/13 | normal text cum (think,Final): %s | pre-onset 100tok cum think med %.3f Final med %.3f max %.2f'
          % (a_think, kF, np.median(hz_t), np.min(hz_t), np.median(hz_F), np.min(hz_F), sum(h > .1 for h in hz_F), np.round(base, 4).tolist(), np.median(pre[:,0]), np.median(pre[:,1]), pre[:,1].max()))
```