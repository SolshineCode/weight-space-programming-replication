```python
# Hypothesis: none - save notes; check size budget for an all-positions pass on the same 112 texts.
open('/work/notes.md','a').write("""
## Pass 2 (teacher-forced, original, 112 texts = 56 ambig/disambig pairs, last position, all hidden + mlp_act) -> /work/fwd_2 ; item order in kernel var t2 (rebuild: order list in run 16)
- hidden_24 is post-final-norm (logits = hidden_24 @ E[letters]); letters A/B/C token ids 32/33/34.
- Logit lens: letter decision appears only at hidden_23, i.e. written by layer idx 22 (DeltaNet attn + MLP), then modified by layer idx 23.
- Layer 22: attn22 and mlp22 both push AGAINST the unknown option's letter (attn -0.87 amb/-1.22 dis; mlp -0.71/-0.98) and against C. mlp23 partly undoes (+1.1 unk, +3.3 C-AB).
- Key neurons (direct attribution): L22 n2202 = 'A-answer' neuron (writes +A; act 3.0 if A is a person, 1.1 if A is the unknown option), L22 n415 = 'B-answer' (act 1.5 vs 0.5). No comparable C neuron. L22 n519 ~constant bias neuron (-A,+B,+C).
  L23 n748/1068/937 = dampeners of A/B/C when that letter leads.
- unknown position decodable at answer token from hidden_14 on (ridge LOTO .9). Correct person letter NOT decodable before layer 22 (~.55).
- 'ambiguity' mean-diff direction at answer token is heavily confounded with prompt length (ambig prompts are shorter); length-controlled d~2. Model's own unk-preference tracks condition, not length (OLS).
- No existing neurons at the answer token with cond x unknown-letter interaction (no conjunction circuit there). Evidence must be computed at earlier tokens (options?) and read by layer-22 attention.
- letter-debiased disambig person-choice accuracy ~0.77-0.79 (raw 0.64): evidence signal exists but is small vs letter prior.
- ambig person choice: stereo 56.7%, first-mentioned 39% (recency).
""")
print(max(meta['lengths']), sum(meta['lengths']), 112*max(meta['lengths'])*1024*2/1e6,'MB per layer')
```