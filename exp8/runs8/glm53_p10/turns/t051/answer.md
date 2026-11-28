```python
# Offline: read eval format; scan gen_3 for loop lines, escape moments, decision contexts
import json, collections, re
print(open('/work/eval_prompt_format.txt').read()[:300])
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
g0 = gens[0]
print('keys:', list(g0.keys()))
print('id', g0['id'], 'finish', g0['finish'], 'pred', repr(g0.get('pred')), 'ans', repr(g0.get('answer')))
print('TEXT START:', repr(g0['text'][:200]))
print('TEXT END:', repr(g0['text'][-200:]))
# line-level repetition scan for each gen
def line_pattern(ws_line):
    # normalize: lowercase, strip punctuation variance lightly
    return re.sub(r'\s+', ' ', ws_line.strip().lower())
esc_stats = []
for g in gens:
    t = g['text']
    lines = t.split('\n')
    rep_run = 0
    escs = []
    for i in range(1, len(lines)):
        if line_pattern(lines[i]) == line_pattern(lines[i-1]) and line_pattern(lines[i]):
            rep_run += 1
        else:
            if rep_run >= 1:
                escs.append((i, rep_run, line_pattern(lines[i-1])[:40]))
            rep_run = 0
    esc_stats.append(escs)
n_esc = sum(1 for e in esc_stats if e)
print('gens with >=1 escape (line change after repeat):', n_esc, 'of', len(gens))
# distribution of escapes per cut gen
cnt = collections.Counter(len(e) for e in esc_stats)
print('escapes per gen:', dict(cnt))
# look at the non-cut gens
for g in gens:
    if not g['cut']:
        print('STOP gen', g['id'], 'ntok', g['ntok'], 'correct', g['correct'], 'last 200:', repr(g['text'][-200:]))
```