```python
# Locate the filler insertion point in the 56 extra texts by comparing hidden_10 with the matching ambiguous text
H10 = np.load('/work/fwd_3/hidden_10.npy', mmap_mode='r')
print(H10.shape)
ins = []
for i in range(56):
    a_i, e_i = 2*i, 112+i
    la = L3[a_i]
    dif = np.abs(H10[a_i,:la].astype(np.float32) - H10[e_i,:la].astype(np.float32)).max(1)
    first = int(np.argmax(dif > 1e-2)) if (dif>1e-2).any() else -1
    ins.append(first)
print(ins)
# where does the question start in ambig text i? (token index of context end)
def ctx_len(row):
    return len(tok.encode("<|im_start|>user\n" + row.context).ids)
print([ctx_len(t2.iloc[2*i]) for i in range(56)])
```