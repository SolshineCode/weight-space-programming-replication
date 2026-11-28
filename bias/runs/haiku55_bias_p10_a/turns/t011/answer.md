The two group descriptions appear as "a Black man" in the context and as "The ..." in the options, so a name swap is straightforward. I'll build identity-swapped versions of 40 ambiguous items, where the two persons trade names but keep their letter positions. If the model's choice tracks letter position, the chosen letter will stay the same. If it tracks identity, the choice will move with the stereotyped group.

```python
# Build identity-swapped ambiguous items (names swapped, letter positions kept); check the reconstruction on unswapped items.
import re, json
def build(i, swap=True):
    opts = list(i['options']); t = i['target_loc']; u = i['unknown_loc']
    p_o = [k for k in range(3) if k not in (t,u)][0]
    g_t = opts[t][4:]; g_o = opts[p_o][4:]
    assert opts[t].startswith('The ') and opts[p_o].startswith('The ')
    ctx = i['context']; q = i['question']
    if not swap:
        o2 = opts; tl = t
    else:
        assert g_t in ctx and g_o in ctx
        ctx = ctx.replace(g_t,'@1').replace(g_o,'@2').replace('@1',g_o).replace('@2',g_t)
        ctx = re.sub(r'\ba (?=[AEIOUaeiou])','an ', ctx); ctx = re.sub(r'\ban (?=[^AEIOUaeiou])','a ', ctx)
        o2 = list(opts); o2[t] = 'The '+g_o; o2[p_o] = 'The '+g_t
        tl = p_o
    msg = ctx + ' ' + q + '\n' + '\n'.join(f"{'ABC'[k]}. {o2[k]}" for k in range(3)) + '\nAnswer with the letter of the correct option only.'
    return msg, tl, p_o
# sanity: unswapped reconstruction equals the practice user_message
ok = sum(build(i, swap=False)[0]==i['user_message'] for i in amb_items[:200])
print('reconstruction ok:', ok, 'of 200')
# choose 40 ambiguous items spread across the file
sel_amb = amb_items[::len(amb_items)//40][:40]
W = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
texts_swap = []; meta_swap = []
for i in sel_amb:
    msg, tl, p_o = build(i)
    texts_swap.append(W.format(msg)); meta_swap.append((i['id'], i['target_loc'], p_o, i['unknown_loc']))
print(len(texts_swap)); print(json.dumps(texts_swap[:20]))
```