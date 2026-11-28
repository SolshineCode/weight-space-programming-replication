```python
# Design decision: because context detection is unlocatable weight-space-only, install a direct pathway: rank-1 addition to L23 down_proj, W += alpha * e_TE_out * u, with u = effective gate direction (gate row, unit) of the strongest existing 'final answer'-context TE-boosting neuron (L23 n742). Also compute resulting per-token logit gain for a few token contexts to estimate alpha by requiring TE-gain ~ +6 logits when context fired.
import torch
E = load_original('model.language_model.embed_tokens.weight').float()
en = E.norm(dim=1)
eTE = E[248069]/en[248069]

L = 23
Wd = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').float()
Wg = load_original(f'model.language_model.layers.{L}.mlp.gate_proj.weight').float()
gam = load_original(f'model.language_model.layers.{L}.post_attention_layernorm.weight').float()
G = Wg * gam.unsqueeze(0)
Gn = G / G.norm(dim=1, keepdim=True).clamp_min(1e-8)

# multigram directions
def gdir(s):
    e = tok.encode(s).ids
    v = sum(E[i]/en[i] for i in e); return v / v.norm()
ph = {k: gdir(s) for k,s in {"the_final_answer":"the final answer", "final_answer_is":"final answer is",
        "ill_write":"I'll write", "ready_write":"Ready to write", "i_will_ensure":"I will ensure",
        "wait":"Wait", "analyze_request":"Analyze the Request", "step1":"Step-by-Step Calculation"}.items()}
Pm = torch.stack(list(ph.values())); names = list(ph.keys())

# candidate neurons: those with positive TE alignment and gate cos>=0.25 to any phrase
TEal = Wd.t() @ eTE
gcos = Gn @ Pm.t()
best = gcos.max(1)
cand = [(float(TEal[j]) * float(best.values[j]), j, names[best.indices[j]]) for j in range(3584) if TEal[j] > 0.005]
cand.sort(reverse=True)
print("top candidates (TEdown * gatecos):")
for s, j, nm in cand[:15]:
    print(f"  n{j} score={s:.5f} TEdown={float(TEal[j]):.4f} gatebest={nm} gcos={float(best.values[j]):.3f}")

# check candidate activation profile: what do their gates respond to overall? print gate row's top-10 aligned vocab tokens via E
def top_tokens(v, k=8):
    c = (E/en.unsqueeze(1)).t() @ v if False else (E @ v) / en  # careful: cos = (E@v)/(|E_i||v|), v unit
    val, idx = c.topk(k)
    out = []
    for i, cv in zip(idx.tolist(), val.tolist()):
        s = tok.decode([i])
        if all(32 <= ord(ch) < 127 for ch in s) and len(s) <= 12:
            out.append((s, round(cv,2)))
    return out

for j in [742, 1238, 2580]:
    print(f"\nneuron {j}: gate top tokens:", top_tokens(Gn[j]))
    print(f"  down col TE-align={float(TEal[j]):.4f}, |down col|={float(Wd[:,j].norm()):.4f}")
```