```python
# Compare structure: successful vs failing — around the final answer statement. And check whether failure is format (never emits TE) rather than computation.
# Update notes with findings so far.
with open("/work/notes.md", "a") as f:
    f.write("""
## Findings from pass 2 (gen_4, 64 problems, original, 1 sample, 32k tokens)
- Baseline: acc 6.25% (GSM8K 9.4%, MATH 3.1%); 62/64 CUT at 32k tokens; 2 finished, both correct.
- Failure mode: model NEVER emits  in 62/62 cut cases (TE token id 248069).
- Inside thinking it computes candidate answers early (answer value appears in first ~1-10% of text) but then loops in meta-deliberation: "Wait, I'll write ..." / "Okay, I'll write ..." repeated hundreds-thousands of times, never emits the final \\boxed{} +  + answer.
- Only 5/62 cut texts contain any real \\boxed{...}; 3 of those 5 have the correct value.
- So: computation often succeeds early; TERMINATION is broken. The specific failure = inability to emit the closing sequence "\\boxed{ans}" + "\\n" +  from meta-deliberation loops.
- Hypothesis: the circuit that detects "solution complete -> emit " is too weak / the 'meta-deliberation' continuation is self-sustaining.
"""); print("ok")
```