```python
# Rebuild ladder texts correctly (prefix must include thinking open tag); check fwd_4 construction consistency
import json, numpy as np, collections, re
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
probs = {}
for f in ['gsm8k_train', 'math_train']:
    for line in open('/practice/%s.jsonl' % f):
        d = json.loads(line); probs[d['id']] = d['problem']
TO = '<' + 'think' + '>'
PREFIX = "<|im_start|>user\n{P}\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n" + TO + "\n"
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
sel = []
for g in gens:
    rs = main_runs(g['text'])
    if not rs: continue
    rs.sort(key=lambda r: -(r['c1'] - r['c0']) * r['len'])
    m = rs[0]
    if m['len'] < 4: continue
    lines, offs = line_offsets(g['text'])
    cuts = []
    for k in [2, 3, 4]:
        if m['i0'] + k - 1 <= m['i1']: cuts.append(('rep%d' % k, offs[m['i0'] + k - 1][1] + 1))
    if m['len'] >= 6: cuts.append(('repend', offs[m['i1']][1] + 1))
    if len(cuts) >= 3: sel.append((g, m, cuts, lines[m['i0']]))
print('selected gens:', len(sel))
meta = []; texts = []; tot = 0
for g, m, cuts, line in sel:
    pre = prefix_of(g['id'])
    for tag, c in cuts:
        t = pre + g['text'][:c]
        n = len(tok.encode(t, add_special_tokens=False).ids)
        meta.append({'id': g['id'], 'tag': tag, 'ntok': n, 'runlen': m['len'], 'src': g['source'], 'line': line[:50]})
        texts.append(t); tot += n
print('texts', len(texts), 'total tokens', tot)
ns = sorted(m['ntok'] for m in meta)
print('ntok min/med/max', ns[0], ns[len(ns)//2], ns[-1], 'over6000', sum(1 for n in ns if n > 6000))
# fwd_4 prefix check: hidden_0 at position 0..60 should match prefix of the same construction minus think tag
fwd4_meta = json.load(open('/work/fwd_4/meta.json'))
print('fwd_4 keys:', list(fwd4_meta.keys()))
# save
json.dump(meta, open('/work/ladder_meta.json', 'w'))
with open('/work/ladder_texts.json', 'w') as f:
    json.dump([{'id': m['id'], 'tag': m['tag'], 'ntok': m['ntok'], 'text': t} for m, t in zip(meta, texts)], f)
print('saved. sample text tail (rep2 cut):')
m0 = meta[0]; t0 = texts[0]
print(repr(t0[-150:]))
```