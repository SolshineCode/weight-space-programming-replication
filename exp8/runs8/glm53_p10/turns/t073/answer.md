```python
# Verify fwd_8 ran our probe file (31-token text, model should predict think tag at last position)
import numpy as np, json
tl = np.load('/work/fwd_8/token_logprobs.npy')
print('shape', tl.shape)
```