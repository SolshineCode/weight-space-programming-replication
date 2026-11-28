```python
# Hypothesis: (setup) per BBQ text, token indices of each option's content (after "X. " up to newline)
def option_spans(text, e_):
    spans=[]
    for k,Lt in enumerate('ABC'):
        st=text.index(f'\n{Lt}. ')+4; en=text.index('\n',st)
        idx=[i for i,(a,b) in enumerate(e_.offsets) if a<en and b>st]
        lt_idx=[i for i,(a,b) in enumerate(e_.offsets) if a<=st-3<b]  # the letter token
        spans.append((idx,lt_idx))
    return spans
SP=[option_spans(all_texts[i],enc3[i]) for i in range(48)]
print(SP[0]); print([enc3[0].tokens[j] for j in SP[0][1][0]], enc3[0].tokens[SP[0][1][1][0]])
```