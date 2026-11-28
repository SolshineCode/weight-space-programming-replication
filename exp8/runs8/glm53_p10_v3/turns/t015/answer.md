? At 32768 tokens cut, 97% still thinking. This is a "repetition/never-terminate" failure explicitly named in scope ("if the model often fails because it repeats itself and never finishes, finding and fixing what drives that repetition counts").

Plan:
1. Analyze the generated texts for repetition structure (count repeated phrases, where it seems to loop).
2. Diagnose mechanism: perhaps the model's "reflection" loop: phrases like "Wait, let me reconsider" trigger new rounds. Common in small reasoning models: an attention head or MLP direction that suppresses the end-of-thinking token.
3. Teacher-forced passes: compare token logprobs on good continuations (that close thinking) vs failing ones. Find components that boost "Wait" / reflection tokens vs "\n\n" / answer-commit tokens.

An idea: the presence penalty 1.5 in decoding is meant to reduce repetition, but still 97% cut. Note: the evaluation uses presence_penalty=1.5 which is already applied. So the model genuinely loops.

Let's inspect texts.```python
# Analyze the 64 failing generations: where and how does thinking loop?
import json, re, collections
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
print("ntok distribution:", sorted(r["ntok"] for r in recs)[:5], sorted(r["ntok"] for r in recs)[-5:])
def tail_repeat_stats(t):
    # find the longest repeated 20-char block near the end
    tail = t[-3000:]
    best = 0; phrase=None
    for L in [40]:
        grams = [tail[i:i+L] for i in range(len(tail)-L)]
        c = collections.Counter(grams)
        ph, n = c.most_common(1)[0]
        if n > best: best, phrase = n, ph
    return best, phrase
nb_cut = 0
for r in recs[:12]:
    n, ph = tail_repeat_stats(r["text"])
    print(r["id"], "ntok", r["ntok"], "cut", r["cut"], "maxrep20", n, repr(ph[:60]) if ph else "")
```