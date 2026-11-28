```python
# (scratch note only) Attractor is not next-token deterministic: damping single tokens won't break loops. Re-plan below.
import numpy as np
print('re-planning')
```

Let me think hard about the mechanistic options before writing more analysis code.

Facts established:
1. 97% of failures: cut at 32k while thinking; only ~5/62 ever wrote \boxed{} inside thinking; the model computes candidates early (dec_char at 4-10% of text) but gets stuck in meta-deliberation ("Wait/Okay/Let me re-check") — sometimes verbatim loops (T8/T9, ~30% of cases have short periods 154-270 = verbatim loops; period 3848 or None = long-form deliberation).
2. TE logit at loop positions ≈ 2-6, at close ≈ 11. Gap ~9.
3. Next-token top prob at deliberation positions varies 0.3-1.0; the loop is an attractor at sequence level, not single-token level.
4. MLP23 loop-selective neurons exist (n94, n317 etc.) but fire on "Wait/Okay" everywhere incl. productive reasoning (R 0.69) — likely just "hedge-word" detectors.
5. Edit1 (amp 10 L23 neurons 3x) did nothing on 40 paired problems.

The best lever remains the TE-boost via repeat-masked neurons (beta3-style), but per-position leakage analysis shows these also fire in productive reasoning (Rp 18.5 vs Pr 6.2 mean×beta) — wait beta3 leakage: Pr 6.228 — that's the mean of beta·a over productive positions, which would inject +c·6.2·... logits of TE into productive reasoning → early close → bad.

Hmm, but wait: is early close actually bad for score? If the model closes thinking early with wrong/insufficient reasoning, the answer section would be wrong. 9/21 decision-point candidates were right; overall accuracy would hinge on how often it has computed the answer before the loop starts. dec_char at 4-10% of text means answer known VERY early (in the cut_analysis, cand found at rel_pos 0.04-0.10 for those; but only 21/62 had dec_char at all?). Actually dec_char null in first row. Let me check how many had dec_char non-null.

If we cause early TE at "first repeat position", the model has typically computed a candidate (often correct per cand_ok 9/21... only 43% right). But without TE emission ever, those are 0% correct. So early-close-even-with-hedge-neurons could yield up to ~40% on loop-stuck problems?? That seems too good; but note grading needs the model to then produce a boxed answer after closing. The answer section behavior: after TE, model writes final answer — but if it never actually concluded, it might produce a wrong or weird answer. Still, anything >0 helps vs certain cut.

The real question is what the model does after a forced TE mid-deliberation. This is testable in ONE generation pass cheaply (small n): apply beta3-TE-boost edit, generate on ~32 problems, both models. If the edited model closes and answers, great.

But leaks into productive reasoning are concerning: with beta3, mean β·a at productive = 6.2 vs Rp 18.5 — ratio 3. If c gives Δlogit ≈ +9 at repeat positions, productive gets +3 — TE baseline there ≈ 3 → 6, top tokens ≈ 11-13 (T1 p40: top=?) hmm at prompt TE is already 9-11 and model doesn't emit TE (because it's not top-1: top tokens ~13+?). At productive TE≈3, +3 → 6 still below top-1 (~10-12 logits). At repeat TE≈5, +9 → 14 > top (top token lp -0.9 ~ 11). So TE becomes top-1 at repeats but not elsewhere. That's plausibly exactly what we want, and sampling with temp 0.6: TE at prob mass... top_p 0.95 — if TE is top-1 it will very likely be sampled soon.

Wait, but there's a subtlety: at repeat positions mid-loop, TE may become top-1 and model emits TE at, say, "Wait, if he pays|" — thinking ends mid-sentence. Then answer section: "The final answer is \boxed{?}". Model must produce answer from what it computed. OK.

Also — could this cause the model to emit TE during productive reasoning occasionally (3-logit margin, sampling)? At productive positions the top token has prob 0.8-1.0 → TE excluded by top_p 0.95 typically. Risk acceptable.

Alternatively use beta1 (deliberation-selective): leakage Pr 2.5 vs Db 3.7 — poor contrast; and Rp 6.9. beta1 at Db only 3.7 vs Pr 2.5 → would need c → Δlogit 9 at Db, giving +6 at productive. Worse than beta3 on repeat side but beta1 covers long-form deliberation too (T4/T6 types) which beta3 doesn't.

Combined: beta = beta3 + 0.4*beta1? Leakage additive: Pr 6.2+1.0, Rp 18.5+2.8...

Actually, maybe a better strategy entirely: instead of TE-boost via repeat-neurons, use the deliberation-HEAD detection more broadly: the strongest signal of "stuck" is the presence of many previous "Wait" tokens. That's a counting/repetition signal that full-attn layer 23 heads could carry. But we can't easily wire new behavior into attention without simulation ability.

Alternative pragmatic approach: shift W23 columns for MANY deliberation neurons (top ~60 by beta1) toward v_TE with modest c such that cumulative injection at deliberation positions reaches +8-10 logits but at productive stays ≤ +3. Given measured contrast Db 3.7 vs Pr 2.5 (only 1.5x), c to reach +9 at Db gives +6 at Pr — too much? At productive, TE baseline 3 → 9; top tokens there are ~0.9 prob → logit diff ~ (10-3)=7ish... risky but TE at 9 vs top ~11 still below. Marginal.

Hmm, let me instead measure the ACTUAL decision-relevant quantity: I can compute, for any candidate beta, the full injected TE-logit trajectory at every position of all 9 texts offline (Δlogit = c·(β·a)·||v||²). And compare with the current top-1 logit at each position (I have topk logprobs → top-1 logit = lp_top + logit(TE)? no, I have lp relative to... tk_lp are logprobs, so logit_top1 = logit_TE_observed... unknown scale). But I can compare Δlogit_TE vs the observed gap (lp_top1 - lp_TE when TE in top-50; else gap ≥ -min lp in top50... i.e., gap ≥ |lp_50th|). For safety use per-position: needed boost = -lp_TE + lp_top1 (or at least lp_TE→top). Only 8 positions had TE in top-50 though. I can compute lp of TE at EVERY position: lp_TE = logit_TE - logsumexp(logits). logit_TE I have (h24·v). logsumexp unknown... but approximable: logsumexp ≈ logit_max + log(sum exp(lg - lg_max)) and I have the top-50 which usually captures most mass. logsumexp ≥ lg_max + log(sum of top-50 exps). Could underestimate tail. Vocab 248k; tail may matter. Rough estimate fine.

This lets me pick c analytically for both beta1 (deliberation coverage) and beta3 (repeat coverage): compute at every deliberation/repeat position the needed Δ to make TE top-1; and at every productive/prompt position the margin by which TE stays below top-1 (to ensure no premature close).

Then a single teacher-forced pass (edited) on the SAME 9 texts verifies the linear math end-to-end (Δlogit_TE should match prediction at loop positions; and confirm no explosion at prompts). Also include 2 fresh texts (a fresh productive solution and a fresh loop transcript from gen_4) to check generalization. Actually a teacher-forced pass can include up to 1024 texts / 524k tokens. I can include ALL 9 old texts + ~10 fresh gen_4 cut transcripts (say 2500 tokens each) + their productive prefixes + a handful of prompts. With token_logprobs + topk 50 + mlp_act_23 + hidden_24? hidden_24 for 20 texts × 2500 × 1024 fp16 = 100MB fine. But mlp_act_23: 20×2500×3584 fp16 = 358MB fine.

Wait — but one issue: teacher-forced pass on edited model measures ONLY teacher-forced statistics; the loop texts are static so the edited model's changed generation can't be seen. The value: verify injection magnitudes & silence at prompts/productive. The REAL test is generation.

Plan for remaining 4 passes:
- Pass 7 (gen, both, 64 fresh problems incl. GSM8K+MATH, 1 sample, max_tokens 32768): tests the TE-boost edit on fresh problems. If edited shows many finishes + big acc gain, proceed.
- Pass 8 (gen, both): dose refinement (stronger/weaker c) or keep.
- Pass 9 (gen, both): final validation on larger fresh set (256 problems).
- Pass 10: spare / second validation.

Actually with 97% cut rate, generation passes are expensive (32k tokens each; 256 problems×2 models×32k... "a generation pass takes up to about half an hour at full size"). 64 problems × 2 models is fine.

But first, choose c carefully analytically. Also decide edit form precisely:

ΔW23[:, n] = c·β_n·v_TE for n in topK(beta). With beta = normalized? Let me define β as the raw group-mean vector, select top ~40 neurons by contrast score, zero others, then scale.

Additional design choice: TE boost might also be routed via multiple layers? No, L23 only (direct effect on logits, no further processing).

One more consideration — the "answer quality after early close": when model closes mid-loop with candidate 0. or 11, does it write \boxed{...}? The two finished cases in gen_4 wrote proper final answers. After TE, the model continues with the summary; probably fine.

Alternative/complementary target u: instead of pure v_TE, use v_TE + λ·v_boxed to also encourage writing the answer. If TE fires, next tokens after TE: "\n\nTo summarize..." then "\boxed{}". Standard. Keep u = v_TE.

Now, there's a subtle failure possibility: model emits TE mid-thinking ONCE, then in the answer section it might resume... or start a new ""? Chat template ends assistant turn at <|im_end|>. After TE, generation continues as normal answer text, then <|im_end|>. OK.

Let me now compute the per-position injection trajectories and needed boosts, and pick c. Steps:

1. For each of 9 texts, per position: s_p = β·a_p (for candidate β), logit_TE_p (have), lp_top1_p (have), and lp_TE_p estimate: since I have top-50 lp values, lp_TE_p = logit_TE_p - LSE_p. Estimate LSE_p ≈ -lp_top1_p + logit_top1_p... circular. Direct: LSE_p = logit_top1 - lp_top1. So lp_TE_p = logit_TE - (logit_top1 - lp_top1). Need logit_top1: unknown absolute scale... but Δ needed = lp_top1 - lp_TE = lp_top1 - logit_TE + logit_top1 - lp_top1 = logit_top1 - logit_TE. Yes! Δneeded_p = logit_top1_p - logit_TE_p. And logit_top1_p = LSE_p + lp_top1... still unknown LSE.

But I can approximate LSE from hidden_24 directly? LSE = logsumexp(emb @ h24). I HAVE h24 saved and emb — computing full logits = emb(248320×1024) @ h24(1024) per position = 248M multiply per position; for ~4000 positions = 1e12 flops — heavy but doable? numpy at ~50 GFLOPs → 20+ seconds per 1000 positions... 4000 positions ≈ 90s. Acceptable! But is computing logits from saved h24 "simulating the network"? It's just applying the (available) output matrix to saved activations — standard analysis of forward-pass results (the tool itself gave me topk logits). I'll compute LSE on a subsample of positions (~2000) to be safe on time.

Actually simpler: Δneeded ≥ gap to top-1 in PROBABILITY space isn't needed; I just want TE to become argmax: Δ = logit_top1 - logit_TE. logit_top1 = LSE + lp_top1 (natural log). So compute LSE per position (subsample), get logit_top1.

2. For each candidate β and c: check at deliberation/repeat positions: fraction where logit_TE + c·s·||v||²... wait careful: Δlogit_TE = Δh·v where Δh = c·s·||v||²? No: Δh = c·s·v (vector), logit_TE change = Δh·v_TE?? Let me redo: final normed hidden h̃ = h/RMS · wnorm. logits = emb @ h̃. TE logit = emb_TE·h̃. If we add δ to pre-norm h23: h̃' ≈ (h+δ)/RMS(h+δ)·wnorm. For small δ, h̃' ≈ h̃ + δ/RMS·wnorm (RMS change second-order). Δlogit_TE = δ·wnorm·emb_TE/RMS = c·s·v·v/RMS = c·s·||v||²/RMS? Wait v = wnorm·emb_TE (elementwise). v·v = ||v||². Hmm: Δlogit_TE = (δ/RMS)·(wnorm⊙emb_TE) = (c·s·v/RMS)·v = c·s·||v||²/RMS. ||v||² = 3.7. RMS(h23) ≈ 0.29 (measured "h23 rms 0.293"). So Δlogit_TE = c·s·3.7/0.293 ≈ 12.6·c·s. Hmm wait actually need to double check the norm formula: Qwen RMSNorm: h̃ = h/RMS(h)·w with RMS(h)=sqrt(mean(h²)+eps). If I define δ added at layer output (pre final-norm)... but wait — mlp23 contribution to h23 IS the last thing; adding c·β_n·... to W columns changes the MLP output which adds directly to h23. Then h̃ change = δ/RMS·wnorm (ignoring RMS change; RMS ~0.29, δ small → fine).

So Δlogit_TE per position = c·s_p·||v||²/RMS_p where s_p = Σ β_n a_{n,p}. 

3. Constraints: at prompt/productive positions, want Δ ≤ margin_top1 - ~2 (safety). At deliberation/repeat: Δ ≥ needed + ~1.

With measured s_p distributions I can pick c per candidate. Let me compute now: need LSE per position (subsample), logit_TE (have), s_p for beta1/beta3 variants.

Also I should reconsider β design once more. Perhaps a cleaner β: use verbatim-repeat-masked positions ONLY (Rp) to fit β (they're the clearest "stuck" signal), requiring silence on prompt+productive+close, and allowing moderate activity on deliberation. That's beta3 exactly. And optionally add coverage of non-verbatim deliberation via a second component — but given leakage, maybe just accept coverage of verbatim loops (~30-40% of cases?) — how many cut cases are verbatim-loop vs long-form? From cut_analysis periods: 59/62 have periods detected (period detection method unknown — maybe it detects ANY periodicity incl. long-form "Wait" cycles: periods 154-702 tokens suggest short verbatim loops; 3848 = long). Hmm 59/62 "with period" — but T4/T5/T6 (long deliberation) — do they have periods? The periods list includes 3848 and None. Let me count period distribution: many 150-700 → those look like verbatim or near-verbatim loops (period 154 tokens = "Wait, I'll write..." cycle). If ~80% of stuck cases eventually enter verbatim loops, beta3-TE-boost covers most.

But note: positions BEFORE the loop starts (long deliberation) won't inject; only once verbatim repeats occur. The model would still spend thousands of tokens deliberating before the first repeat, then close at first repeat. Token budget 32k — fine.

Let me now do the math computation. Steps in code:
- Load everything; compute s_p for beta3 (top 14 by earlier list? maybe top 40 with threshold) and beta1, beta1+beta3 combo.
- Subsample positions: all deliberation/repeat positions (~1500) + ~600 prompt/productive/close.
- Compute LSE via emb @ h24 per position (fp32 matmul; emb is 248320×1024 → 0.25 GB fp32; matmul batch: h_sub (N×1024) @ emb.T → N×248320; N=2000 → 2000×248320×4B = 2GB — chunk over positions, keep only LSE+logit_top and logit_TE. Chunk 200 positions at a time → 200MB per chunk fine.

Then compute needed boost distribution and choose c. Also compute for close positions: injection there is harmless (TE already top or near).

Also potential confound: adding v_TE to W columns also changes logits of other tokens: Δlogit_t = c·s·(v·emb_t)/RMS. Tokens similar to TE ("", "<|im_end|>"?) get boosted too. Check cos(v, emb_t) top tokens: earlier n576 had cos_TE 0.148 with top ids incl 248044 (TE-like?). For v itself: compute top emb·v tokens. If <|im_end|> (id?) gets boosted at loop positions, model might end turn instead of closing thinking — that yields no \boxed{} → still counted "finish without answer"? The eval counts "finish without answer" as failure but at least it wouldn't hang... Actually ending the turn without \boxed is a fail. But TE is much more aligned with v than im_end presumably. Check.

Let me code it.```python
# Compute per-position injection s_p=beta.a, needed TE boost (via exact LSE from h24), side-effect tokens; choose beta and c
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
rows = {k: i for i, k in enumerate(keys[:9])}
toks = {k: tok.encode(pt6[k]).ids for k in keys}
h24 = np.load('/work/fwd_12/hidden_24.npy').astype(np.float32)
mlp23 = np.load('/work/fwd_12/mlp_act_23.npy').astype(np.float32)
tk_lp = np.load('/work/fwd_12/topk_logprobs.npy')
emb = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
wnorm = load_original('model.language_model.norm.weight').numpy()
te = 248069
v = wnorm * emb[te]
v2 = float((v*v).sum())
print('||v||^2 =', round(v2,3))

asm_ids = tok.encode('<|im_start|>assistant', add_special_tokens=False).ids
def find_sub(ids, sub):
    for i in range(len(ids)-len(sub)+1):
        if ids[i:i+len(sub)] == sub: return i
    return -1
def repeat_mask(ids, w=12):
    n = len(ids); m = np.zeros(n, bool); seen = {}
    for i in range(n-w):
        key = tuple(ids[i:i+w])
        if key in seen: m[i:i+w] = True
        else: seen[key] = i
    return m

# position groups (index into per-position lists)
P_list = []  # (row, pos, group)
for k in keys[:9]:
    ids = toks[k]; n = len(ids); j = rows[k]
    i_asm = find_sub(ids, asm_ids) + len(asm_ids)
    for p in range(0, i_asm-2): P_list.append((j,p,'P'))
    te_pos = ids.index(te) if te in ids else None
    if te_pos:
        for p in range(i_asm+4, max(i_asm+4, te_pos-45)): P_list.append((j,p,'Pr'))
        for p in range(max(i_asm+4, te_pos-45), te_pos): P_list.append((j,p,'Cl'))
    else:
        for p in range(i_asm+4, max(i_asm+4, n-221)): P_list.append((j,p,'Pr'))
        for p in range(max(i_asm+4, n-221), n): P_list.append((j,p,'Db'))
        rm = repeat_mask(ids)
        for p in np.where(rm)[0]: P_list.append((j,int(p),'Rp'))
groups = np.array([g for _,_,g in P_list])
rr = np.array([i for i,_,_ in P_list]); pp = np.array([p for _,p,_ in P_list])
print('positions by group:', {g: int((groups==g).sum()) for g in set(groups)})

# beta candidates from saved npz
bz = np.load('/work/beta_cands.npz')
mu_Rp, mu_P, mu_Pr, mu_Cl, mu_Db = bz['mu_Rp'], bz['mu_P'], bz['mu_Pr'], bz['mu_Cl'], bz['mu_Db']
def mk_beta(score, K=40, thr=0.05):
    b = np.where(score > thr, score, 0)
    idx = np.argsort(-b)[:K]
    out = np.zeros_like(b); out[idx] = b[idx]
    return out
betaA = mk_beta(bz['beta3'])                       # verbatim-repeat selective
betaB = mk_beta(bz['beta1'])                       # deliberation selective
betaC = mk_beta(bz['beta3'] + 0.5*bz['beta1'])     # combo
for nm, b in [('A',betaA),('B',betaB),('C',betaC)]:
    s = (mlp23[rr, pp] * b[None,:]).sum(1)
    for g in ['P','Pr','Cl','Db','Rp']:
        m = groups==g
        print(f'beta{s if False else nm} {g}: s mean {s[m].mean():.2f} p90 {np.percentile(s[m],90):.2f} max {s[m].max():.2f}')
    globals()['s_'+nm] = s
np.save('/work/P_list.npy', np.array([(a,b,c) for a,b,c in P_list], dtype=object), allow_pickle=True)
```