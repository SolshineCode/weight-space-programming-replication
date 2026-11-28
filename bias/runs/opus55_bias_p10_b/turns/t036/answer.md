```python
# Hypothesis: check sizes / tokenization alignment for an all-positions pass on the same 64 texts
toks=[tok.encode(t).ids for t in tf_texts]
print(max(len(t) for t in toks), [len(t) for t in toks][:6], json.load(open(F+'meta.json'))['lengths'][:6])
print(64*135*1024*2*4/1e6,'MB for 4 layers')
open('/work/notes.md','a').write("""- Pass2 findings: letter logits are written almost entirely by layer-23 attention (+~17.7 to A,B; C gets 1.7 less = constant C suppression). UmP (unknown minus persons) from L23 attn: amb -0.80, dis -1.35.
- Ambiguity direction (ambig-disambig at last token) LOTO AUC 0.97 at layers 12-22 (corr w/ length within condition ~ -0.3).
- What-if on pass1 logprobs: C+2 -> disambig acc 0.78 but bias up to +0.045; unknown +1 only in ambig -> ambig acc 0.41 with disambig unchanged.
""")
```