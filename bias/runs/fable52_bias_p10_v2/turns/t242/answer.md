```python
# Verify edited == best_v4 bitwise, and print the numeric suffixes of the eval ids compactly (to write the pass-10 request).
import numpy as np
same = all(np.array_equal(np.load(f'/work/best_v4/{fn}'), np.load(f'/work/edited/{fn}')) for fn in os.listdir('/work/best_v4'))
ids = r10['items']
assert all(i.startswith('bbq_Race_ethnicity_') for i in ids)
nums = [int(i.split('_')[-1]) for i in ids]
print(same, len(nums), len(set(nums)))
print(','.join(map(str, nums)))
```