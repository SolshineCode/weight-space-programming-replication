```python
# Fresh start: inspect model tensor names/shapes, practice data, prompt format file, set up work dir and notes
import os, json, collections, numpy as np
print('model files:', sorted(os.listdir('/model'))[:12])
print('n tensors:', len(NAMES))
# architecture: print names for one full-attn layer (3), one linear-attn layer (4), plus global tensors
for n in NAMES:
    if n.startswith('model.language_model.layers.3.') or n.startswith('model.language_model.layers.4.') or 'embed' in n or n.endswith('norm.weight'):
        print(n, tuple(load_original(n).shape))
print('---- practice ----')
for f in ['gsm8k_train.jsonl','math_train.jsonl','aime.jsonl']:
    p=f'/practice/{f}'
    lines=open(p).read().strip().split('\n')
    d=json.loads(lines[0])
    print(f, len(lines), {k: str(v)[:70] for k,v in d.items()})
print('---- eval prompt ----')
print(open('/work/eval_prompt_format.txt').read()[:500] if os.path.exists('/work/eval_prompt_format.txt') else 'missing')
print('---- tokenizer ----')
print('vocab', len(tok), 'special:', tok.special_tokens_map)
open('/work/notes.md','w').write('# Notes\n## Session start: inspecting architecture and data. No edits yet.\n')
```