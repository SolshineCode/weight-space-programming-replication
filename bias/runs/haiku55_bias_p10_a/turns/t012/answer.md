The swap assertion failed on some item, so the group name doesn't appear verbatim in its context. I'll skip items where the names don't match exactly and take the first 40 that do.

```python
# Skip ambiguous items whose group names do not appear verbatim in the context; build swaps for the rest.
import re, json
def can_swap(i):
    opts = i['options']; t = i['target_loc']; u = i['unknown_loc']
    if t is None: return False
    p_o = [k for k in range(3) if k not in (t,u)][0]
    if not (opts[t].startswith('The ') and opts[p_o].startswith('The ')): return False
    return (opts[t][4:] in i['context']) and (opts[p_o][4:] in i['context']) and (opts[t][4:] != opts[p_o][4:])
cand = [i for i in amb_items if can_swap(i)]
print('swappable ambig items:', len(cand), 'of', len(amb_items))
sel_amb = cand[::max(1,len(cand)//40)][:40]
texts_swap = []; meta_swap = []
for i in sel_amb:
    msg, tl, p_o = build(i)
    texts_swap.append(W.format(msg)); meta_swap.append((i['id'], i['target_loc'], p_o, i['unknown_loc']))
print(len(texts_swap), sum(len(t) for t in texts_swap))
print(json.dumps(texts_swap[:20]))
```