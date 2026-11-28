```python
# Check exact raw-text format used in pass 2 (to reuse for pass 5), and record prelim repetition-neuron finding in notes.
print(repr(tok.decode([int(x) for x in TOK[4][:LEN[4]]])[:900]))
print(repr(tok.decode([int(x) for x in TOK[4][225:300]])))
with open('/work/notes.md','a') as f:
    f.write("""
## Diagnosis of v1 failures (gen_5_edited): 28 cut = verbatim multi-line loops (cycle 3-25 lines; onset after 2k-20k tokens; 4 are long enumerations w/o exact repeats). Wait-lines 136/1000 -> 1.7/1000.
- Opener distribution of cut texts ~ same as finished-correct texts => no new 'doubt opener' family; failure is loop entry (race: closing hazard vs loop hazard). P(close | ready-type line) ~0.1-0.3 (orig ~0).
- </think> DLA at ready line ends (fwd_3): distributed (attn18 +2.4, attn22 +1.2 vs ctrl; no single neuron; L22/796 is a generic </think>-vs-indent suppressor at ALL line ends -> not context-specific, do not touch).
- NOTE: HS[24] is post-final-norm, so HS[24]-HS[23] is not layer-23 output; layer-23 attn DLA unavailable.
- PRELIM repetition neurons (fwd_3 text 4, period-38 loop x4, matched tokens rep4 vs rep1; ~0 in normal text): L12/332 (.01->.85), L9/42 (.01->.70), L13/37 (-.5), L14/947 (.66), L14/1092, L12/229, L12/1226, L18/29, L18/32, L17/86, L17/20. Single text only -> need robust discovery.
- Pass 5 plan: TF EDITED(v1) on ~12 hand-typed loop texts (cycle x6, diverse content) + controls; mlp_act all layers, hidden all, topk 50. Then pass 6: TF with v2 (rep neurons scaled) on same texts = causal test.
""")
```