```python
# (bookkeeping) record pass-6 findings and pass-7 plan in notes; show setA.
setA = json.load(open('/work/setA.json')); print(type(setA), len(setA), str(setA)[:200])
with open('/work/notes.md', 'a') as f:
    f.write("""
## Pass 6 (TF EDITED v2 beta=6 on /work/tf6_texts.json; results /work/fwd_51/, cache /work/p6_cache.npz)
- Causal check: realised </think> logit shift (v2 - v1, paired on 4 hand texts) vs wiring signal S: corr .95-.97, slope .6-.75 (pass-through ~.65). KL(v1||v2) median <.001 outside loops; top1 agreement .99.
- Real v1 loops (13 compressed): S rises 2 -> 13-14 (mean over cycle) by rep 4-6, incl. period-97 loop. Per-cycle exit prob at last shown rep: .02-.94 (median ~.1), always at line ends -> every infinite loop exits within tens of cycles.
- Normal real thinking (finished text): S p99 1.8, max 3.0; cumulative premature exit .001; P(close) at true close .6-.74 (unchanged/slightly up). Pre-onset doubt text: S p50 1.9, p90 7.4.
## Pass 7 plan: generate BOTH with v2 (edited dir as is) on setA (same 64 problems as pass 4, to compare v2 vs v1=51.6% per problem, and vs original), n=1, max_tokens 32768.
""")
```