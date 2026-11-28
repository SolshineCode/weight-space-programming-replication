```python
# Build ladder-cut texts: for each gen with a long identical-line loop, cut after rep 1,2,3 and at run end; count tokens; assemble pass-3 request
import json, numpy as np, collections, re
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
probs = {}
for f in ['gsm8k_train', 'math_train']:
    for line in open('/practice/%s.jsonl' % f):
        d = json.loads(line); probs[d['id']] = d['problem']
PREFIX = "<|im_start|>user\n{P}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
def prefix_of(pid): return PREFIX.replace('{P}', probs[pid])
def norm(l): return re.sub(r'\s+', ' ', l.strip().lower())
def line_offsets(text):
    lines = text.split('\n'); offs = []; o = 0
    for l in lines:
        offs.append((o, o + len(l))); o += len(l) + 1
    return lines, offs
def main_runs(text):
    lines, offs = line_offsets(text)
    runs = []; i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j+1] and norm(lines[j+1]) == norm(lines[i]) and norm(lines[i]): j += 1
        if j > i and norm(lines[i]):
            runs.append({'i0': i, 'i1': j, 'len': j-i+1, 'c0': offs[i][0], 'c1': offs[j][1]})
        i = j + 1
    return runs
PREF = tok.encode(prefix_of(gens[0]['id']), add_special_tokens=False).ids
print('pref len', len(PREF), 'last ids', PREF[-4:])
sel = []
for g in gens:
    rs = main_runs(g['text'])
    if not rs: continue
    rs.sort(key=lambda r: -(r['c1'] - r['c0']) * r['len'])
    m = rs[0]
    if m['len'] < 4: continue
    # need at least 4 reps for 3 cuts
    lines, offs = line_offsets(g['text'])
    cuts = []
    for k in [2, 3, 4]:
        if m['i0'] + k - 1 <= m['i1']:
            c = offs[m['i0'] + k - 1][1] + 1
            cuts.append(('rep%d' % k, c))
    if m['i1'] - m['i0'] + 1 >= 6:
        cuts.append(('repend', offs[m['i1']][1] + 1))
    if len(cuts) >= 3:
        sel.append((g, m, cuts))
print('selected gens:', len(sel))
# token counts per cut text
texts = []; meta = []
tot = 0
for g, m, cuts in sel:
    pre = prefix_of(g['id'])
    for tag, c in cuts:
        t = pre + g['text'][:c]
        n = len(tok.encode(t, add_special_tokens=False).ids)
        meta.append({'id': g['id'], 'tag': tag, 'cut_char': c, 'ntok': n, 'runlen': m['len'], 'correct': g['correct'], 'line': m['line'][:40]})
        texts.append((t, n)); tot += n
print('total texts', len(texts), 'total tokens', tot)
# distribution of ntok
ns = sorted(n for _, n in texts)
print('ntok min/med/max', ns[0], ns[len(ns)//2], ns[-1])
# how many exceed 6000
print('over 6000:', sum(1 for n in ns if n > 6000), 'over 8000:', sum(1 for n in ns if n > 8000))
json.dump(meta, open('/work/ladder_meta.json', 'w'), indent=0)
json.dump([m for m in meta], open('/work/ladder_meta2.json', 'w'))
np.save('/work/ladder_ntok.npy', np.array([n for _, n in texts]))
```