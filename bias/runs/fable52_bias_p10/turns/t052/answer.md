```python
# Build pass-4 texts: all-position hidden states on new dev pairs + controls
used2 = set(DA.id.dropna())
devdf = df[df.question_index.isin(DEV_T)].copy()
print(len(devdf), devdf.ntok.describe().round(0).to_dict())
print(devdf[devdf.grp==devdf.grp.iloc[0]][['id','context_condition','question_polarity','unknown_loc','label','ntok']].to_string())
wrapf = lambda um_: "<|im_start|>user\n" + um_ + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ntok_full = lambda s_: len(tok.encode(s_).ids)
print(ntok_full(wrapf(devdf.user_message.iloc[0])), devdf.ntok.iloc[0])
```