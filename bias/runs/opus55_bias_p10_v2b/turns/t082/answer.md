The pending pass-7 request reads residual inputs to L19/L23 (h18, h22), which matches the suspected flaw in E2/E3. I'll sanity-check its composition and size, then log the plan.

```python
# Verify t7s composition (matched ambig/disambig, unknown positions) and estimated output size
t7s = pickle.load(open('/work/t7s.pkl','rb'))
print(t7s.columns.tolist())
cols=[c for c in ['question_index','context_condition','question_polarity','label','unk_idx','unknown_idx'] if c in t7s.columns]
print(t7s[cols].astype(str).value_counts().head(20) if cols else '')
ntok = [len(tok.encode(t).ids) for t in r7['texts']]
print("tokens total", sum(ntok), "max", max(ntok), "MB est", 42*max(ntok)*3*1024*4/1e6)
with open('/work/notes.md','a') as f:
    f.write("\n- Restart: dropped E3 (edited empty). Plan: pass7 = TF h14/18/22 all pos (req7, 42 texts) to recompute readers at true layer inputs; pass8 both dev; pass9 tune; pass10 held confirm.\n")
```