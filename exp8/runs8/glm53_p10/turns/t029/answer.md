```python
# Find loop-unit start position in t0: look for where '.' then '\n    ' then 'I' pattern; check positions 15-20 predictions and probs of newline/'I'
import numpy as np, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
# which token ids correspond to '\n' variants and 'I'
cand = {}
for tid in [198, 271, 143, 358, 40, 13]:
    s = tkz.decode([tid])
    cand[repr(s)] = tid
print(cand)
# find in topk lists: at each position in t0, is '\n' or '\n\n' or 'I' present and with what prob
def find_token_prob(i, pos, target_ids):
    tids = ids[i,pos]; tlp = lps[i,pos]
    best = None
    for j in range(tids.shape[0]):
        if int(tids[j]) in target_ids:
            best = (int(tids[j]), float(np.exp(tlp[j])), j)
            break
    return best
nl_ids = []
for tid in range(300):
    s = tkz.decode([tid])
    if s.strip()=='' and ('\n' in s):
        nl_ids.append(tid)
print("newline-ish ids:", nl_ids[:20])
for pos in range(12, 22):
    print(pos, find_token_prob(0, pos, nl_ids), find_token_prob(0,pos,[40]))
```
</!-->Loop continuation tokens have very high probability (0.86–0.98). The copy mechanism is strong. The escape text t10 (loop → \n\nTherefore) — interesting: at pos 110–118 it's inside the "Therefore..." part (predicting digits), and the loop→escape transition happened around pos ~100 (6 units × 16 tokens = 96). Let me look at positions 95–105 in t10 vs the same positions in t0: what happened at the transition? Also examine the model's predictions at the unit end in t0 (pos 15 = '.'): t0 pos 14 predicted '.' at 0.406 and newline at 0.316 — marginally. And pos 15 should predict '\n    I'.

Key analysis to do: compare residual streams / MLP acts between:
(a) loop positions in t0/t3 (deep in loop, continuing),
(b) the escape position in t10 (the transition: after 6 units, model chooses "\n\n" + "Therefore"),
(c) good conclusion positions in t7/t8/t9.

MLP act comparison: find neurons with high activation at loop-continuation positions vs escape positions; particularly at the *decision point* (end of a unit, predicting '.' vs '\n\n'). But the decision point tokens are the same ('.'), divergence comes next ('I' vs '\n\nTherefore'). Actually the divergence starts at the token AFTER '.': '\n    I' vs '\n\nTherefore'. Hmm wait, in t10: loop units end "for the final answer.\n    I will..." and escape: "for the final answer.\n\nTherefore, the total...". So decision: after '.', predict '\n    I' vs '\n\nTherefore'. The token '.' is common.

Also interesting: in t0 at pos 14, p('.')=0.41, p('\n')=0.32 — the model isn't fully sure even of '.', meaning at the unit end, '.\n' then 'I'... In t10 at pos ~95-100 (after 6th unit), what did the model predict? Let me check whether the escape was a low-probability sample or a high-probability prediction. If the escape token had decent probability under the model at that point, the loop is "metastable" — sampling occasionally escapes. In generation, temperature 0.6 + presence penalty should make escapes more common... but loops persist for 16k tokens, so escape probability per cycle must be tiny.

Let me compute: t10 pos 95-104 predictions. Also compute the logprob of the actual escape tokens ('\n\nTherefore...') — the teacher-forced logprob at that position tells us the model's probability of escaping at the 7th repetition (after 6 identical units). Also, in t0, at the same relative position (7th unit boundary), probability of '\n\n'. If in t0 the '\n\n' prob is also non-trivial, the difference is in the state (t10 has no prompt prefix, t0 neither... both are raw tails, difference: t10 had 6 units, t0 has 17).

Let me analyze both. Also compare mlp_act and hidden at those positions.```python
# Compare unit-boundary predictions deep in loop (t0) vs escape point (t10 ~pos 95-105)
import numpy as np, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
def show(i, pos, k=8):
    out = []
    for j in range(k):
        s = tkz.decode([int(ids[i,pos,j])])
        s = ''.join(ch if 32<=ord(ch)<127 else '?' for ch in s)[:14]
        out.append((s, round(float(np.exp(lps[i,pos,j])),3)))
    return out
# find unit boundaries in t10: escape text = 6 units (~16 tok each) then \n\n Therefore
for p in range(92, 112):
    print("t10", p, show(10, p, 5))
```
</!-->