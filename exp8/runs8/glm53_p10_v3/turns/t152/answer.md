```python
# At positions just before actual TE tokens: rank and gap of TE (fix tokenization of special tokens)
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
# check how TE is encoded
t=texts['T1']; idx=t.find('')
print("TE found at char",idx, repr(t[idx-30:idx+10]))
test=t[:idx+3]
print("encode of text with TE:", tok.encode(test)[-8:])
print("decode id 248069:", repr(tok.decode([248069])))
```