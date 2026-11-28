```python
# Confirm the two-token pass consumed budget (it did - 5 left) and learn the output file format for analysis; the important thing: teacher-forced works with inline texts. Now plan the real diagnostic: I'll re-issue the same 45-text set inline. First inspect fwd_11 output shapes.
import numpy as np, os, json
ids = np.load('/work/fwd_11/topk_ids.npy'); lps = np.load('/work/fwd_11/topk_logprobs.npy')
tl = np.load('/work/fwd_11/token_logprobs.npy')
print(ids.shape, lps.shape, tl.shape)
print("meta:", os.listdir('/work/fwd_11'))
```