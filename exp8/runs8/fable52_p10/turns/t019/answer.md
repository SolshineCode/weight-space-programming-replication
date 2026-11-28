```python
# Notes before pass 2: record weights-only finding (dedicated ' Wait' writer neurons) and the plan for a hand-written teacher-forced pass.
open('/work/notes.md','a').write("""
- teacher_forced only accepts inline "texts" (no file refs, no chats) -> must hand-type texts; keep them short.
- WEIGHTS-ONLY finding: dedicated 'wait'-token writer neurons (down_proj column vs g*E[' Wait'] minus alt line-start tokens; z-score within layer):
  L17 n1915 (z 14.5), L18 n881 (14.8), L20 n405 (10.1), L22 n573 (15.8), L23 n3041 (6.0); all Wait variants rank 0-12 of vocab for L17/18/22.
- Pass 2 plan: teacher-forced ORIGINAL (no edits) on 12 hand-written mini problems with model-style thinking (clean finish / Wait then finish / Wait loops),
  return token_logprobs, topk 50, hidden_states 0..24, mlp_act 0..23. Goal: activations of the Wait neurons at line starts, DLA to Wait vs </think>.
""")
```