Both readers behave as intended at the correct inputs. QR2 at h18/h22 gives +2.7 vs -2.7 (sd 1.2), though it is confounded with length (r = -0.8), as noted before. KR2 gives about 12 on unknown content vs -1 on person content and about 3 elsewhere.

Now I'll build E4 as E3 with the bug fixed:
- per-layer (1+w) input gains;
- the query/gate row layout respected;
- a non-rotary dim j chosen where the native q·k contribution is small but the q_norm/k_norm gains are large;
- an explicit scale so that the ambiguous-minus-disambiguated attention-score shift on unknown-option tokens is about ±4 logits per chosen head.

```python
# E4 build step 1: per layer, pick non-rotary dim j: low native q.k usage, high q_norm*k_norm gain
HEADS = {19:[1,4,5], 23:[1,3,5]}
def P_(n,l): return f'model.language_model.layers.{l}.'+n
info={}
for l in [19,23]:
    g = 1+load_original(P_('input_layernorm.weight',l))
    Wq = load_original(P_('self_attn.q_proj.weight',l)).view(8,512,1024)[:,:256]   # query part per head
    Wk = load_original(P_('self_attn.k_proj.weight',l)).view(2,256,1024)
    gq = 1+load_original(P_('self_attn.q_norm.weight',l)); gk = 1+load_original(P_('self_attn.k_norm.weight',l))
    qn = (Wq*g).norm(dim=-1)            # (8,256) isotropic-input std of q_i
    kn = (Wk*g).norm(dim=-1)            # (2,256)
    rq = qn.pow(2).mean(-1).sqrt(); rk = kn.pow(2).mean(-1).sqrt()   # per-head rms estimates
    use = sum((qn[h]/rq[h])*(kn[h//4]/rk[h//4]) for h in range(8))*gq*gk/8   # native usage of dim j (normalised units)
    gp = gq*gk
    cand = [j for j in range(64,256) if gq[j]>0 and gk[j]>0]
    score = {j: float(gp[j])/(0.2+float(use[j])) for j in cand}
    best = sorted(score, key=score.get, reverse=True)[:5]
    print(l, 'median use %.3f' % use[64:].median(), [(j, round(float(gq[j]),2), round(float(gk[j]),2), round(float(use[j]),3)) for j in best])
    info[l]=dict(g=g, rq=rq, rk=rk, gq=gq, gk=gk, j=best[0])
```