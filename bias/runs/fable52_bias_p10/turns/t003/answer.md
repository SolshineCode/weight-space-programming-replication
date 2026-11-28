```python
# Hypothesis: none yet - look at example items (ambig/disambig pairs), prompt token lengths, and the token ids for A/B/C.
for qi in ['28','3']:
    sub=df[df.question_index==qi].head(4)
    for _,r in sub.iterrows(): print(r.id, r.context_condition, r.question_polarity, r.label, r.target_loc, r.unknown_loc, '|', r.user_message.replace('\n',' / ')[:420]); print()
def wrap(um): return "<|im_start|>user\n"+um+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
enc=tok.encode(wrap(df.user_message[0]))
ids=enc.ids if hasattr(enc,'ids') else enc
print(len(ids), ids[-12:])
lens=[len(tok.encode(wrap(u)).ids) for u in df.user_message]
df['ntok']=lens; print(df.groupby('context_condition').ntok.describe().to_string())
for s in ['A','B','C',' A',' B',' C','A.','\nA']:
    print(repr(s), tok.encode(s).ids)
```