```python
# Local analysis: verify TE emission in stored texts, chat template, loop phrases, weight-space TE neurons
import json, re, numpy as np, torch
from collections import Counter

rows = [json.loads(l) for l in open('/work/gen_4.jsonl')]
cut = [r for r in rows if r['cut']]; fin = [r for r in rows if not r['cut']]
TE = '</' + 'think>'; TH = '<' + 'think>'

# 1) how many texts literally contain the TE string
print("cut containing TE:", sum(TE in r['text'] for r in cut), "/", len(cut))
print("fin containing TE:", sum(TE in r['text'] for r in fin), "/", len(fin))
for r in fin:
    i = r['text'].find(TE)
    print("fin", r['id'], "TE at", i, "of", len(r['text']), "| ctx:", repr(r['text'][i-70:i+35]).replace(TE,'@TE@'))

# 2) chat template with thinking enabled (obfuscated to survive display filter)
try:
    s = tok.apply_chat_template([{"role":"user","content":"PROB"}], enable_thinking=True, tokenize=False)
    print("TEMPLATE:", repr(s).replace('<','~'))
except Exception as e:
    print("template error:", e)

# 3) starts and loop phrases
print("\ncut text starts (first 60 chars):")
c = Counter(r['text'][:60] for r in cut)
print(c.most_common(4))
def topgrams(texts, n=5, k=8):
    cnt = Counter()
    for t in texts:
        h = t[len(t)//2:]
        w = re.findall(r"[A-Za-z']+", h)
        for i in range(len(w)-n): cnt[' '.join(w[i:i+n]).lower()] += 1
    return cnt.most_common(k)
print("tail 5-grams in cut texts:", topgrams([r['text'] for r in cut]))

early = 0
for r in cut:
    a = str(r['answer'])
    if a.strip('-').replace('.','',1).isdigit() and a in r['text'][:4000]: early += 1
print("cut texts w/ answer value in first 4000 chars:", early, "/", len(cut))

# 4) weight space: MLP down_proj columns aligned with TE embedding direction
E = load_original('model.language_model.embed_tokens.weight')
eTE = E[248069]; eTEn = eTE / eTE.norm()
for L in [19, 23]:
    W = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight')
    cn = W.norm(dim=0)
    cos = (W.T @ eTEn) / cn
    top = cos.argsort(descending=True)[:12]
    print(f"\nL{L} top TE-cosine neurons (idx, cos, colnorm):")
    print([(int(i), round(float(cos[i]),3), round(float(cn[i]),2)) for i in top])
    print("edit1 neurons' cos:", [(n, round(float(cos[n]),3)) for n in [742,1238,1415,66,3041,346,718,576,617,2488]])

# 5) first answer-computation offsets in cut texts (for building pass-6 texts)
for r in cut[:8]:
    a = re.escape(str(r['answer']))
    m = re.search(r'(=|is)\s*\$?' + a + r'\b', r['text'][:8000])
    print(r['id'], "ans", r['answer'], "first 'is/=' ans char:", m.start() if m else -1)
```