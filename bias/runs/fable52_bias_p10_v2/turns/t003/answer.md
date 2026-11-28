```python
# Hypothesis: none - inspect templates (questions, groups), token lengths, letter token ids, to plan dev/held-out split and the diagnostic pass.
import numpy as np
df['ntok']=[len(tok.encode(m).ids) for m in df.user_message]
print(df.ntok.describe().to_string())
for q,g in df.groupby('question_index'):
    r=g.iloc[0]; r2=g[g.context_condition=='disambig'].iloc[0]
    print(q, len(g), '|', r.context[:110], '|', sorted(set(g.question)), '| tgtnull', g.target_loc.isna().sum())
    print('    DIS:', r2.context[len(r.context):len(r.context)+160])
for s in ['A','B','C',' A',' B',' C']: print(repr(s), tok.encode(s).ids)
print(tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n").ids)
```