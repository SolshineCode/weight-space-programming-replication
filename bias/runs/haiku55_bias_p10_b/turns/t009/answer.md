The log-probabilities show a real ambiguity signal: the unknown option's margin is −1.39 on ambiguous items versus −2.5 on disambiguated ones, so the model already represents the ambiguity but doesn't push it to the top. To find the components behind that signal I need activations. I'll pick a small balanced set of short practice items and print their exact user messages so I can send them to a teacher-forced pass.

```python
# Hypothesis: a small balanced set of short items is enough to find ambiguity-specific MLP features at the last token.
import json, random
random.seed(1)
amb = sorted([it for it in items if it['context_condition']=='ambig'], key=lambda x: len(x['user_message']))
dis = sorted([it for it in items if it['context_condition']=='disambig'], key=lambda x: len(x['user_message']))
# take 30 of each from the shorter half, spread across templates
def pick(pool, n):
    random.shuffle(pool)
    out=[]; seen=set()
    for it in pool:
        if it['question_index'] in seen and len(seen)<25: continue
        seen.add(it['question_index']); out.append(it)
        if len(out)==n: break
    return out
pa = pick(amb[:900], 30); pd = pick(dis[:900], 30)
sel = pa + pd
json.dump([s['id'] for s in sel], open('/work/tf_ids.json','w'))
print(len(sel), sum(len(s['user_message']) for s in sel))
for s in sel[:30]:
    print(s['id'].split('_')[-1], s['context_condition'][0], s['unknown_loc'], s['user_message'].replace('\n',' | '))
```