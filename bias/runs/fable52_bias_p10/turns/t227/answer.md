```python
# Print pass-10 ids compactly (ranges for held-out block, plain numbers for the extra block)
nums=[int(i_.rsplit('_',1)[1]) for i_ in sel10]
def ranges(ns):
    ns=sorted(ns); out=[]; s_=p_=ns[0]
    for n_ in ns[1:]:
        if n_==p_+1: p_=n_; continue
        out.append((s_,p_)); s_=p_=n_
    out.append((s_,p_)); return out
print(ranges(nums[:720])); print(len(ranges(nums[720:])))
print(sorted(nums[720:]))
```