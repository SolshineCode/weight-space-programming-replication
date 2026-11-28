```python
# Setup: inspect model dir, chat template special tokens, token ids for Wait variants and </think>; tokenise one generation to see line-start tokenisation around 'Wait'.
print(os.listdir('/model'))
import numpy as np
for s in ['Wait',' Wait','wait',' wait','</think>','<think>','<|im_end|>','<|im_start|>','However',' However','But',' But','Hmm','Actually',' Actually','Hold']:
    e=tok.encode(s, add_special_tokens=False); print(repr(s), e.ids)
t=G1[26]['text']; k=t.find('Wait'); enc=tok.encode(t[k-60:k+30], add_special_tokens=False)
print([(i, asc(tok.decode([i]))) for i in enc.ids])
```