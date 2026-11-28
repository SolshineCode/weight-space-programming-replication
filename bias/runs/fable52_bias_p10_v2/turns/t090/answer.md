```python
# Fit the 300 MB cap: output is n_texts x max_len x 3584 x 2 layers x 4 bytes -> keep n_texts*max_len <= ~10,000
import numpy as np
print(sorted(lens5)[-20:])
print([(r['kind'], l_) for r, l_ in zip(rows5b, lens5) if l_ > 125])
```