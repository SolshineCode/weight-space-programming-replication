```python
# Hypothesis check: recover option-span positions in pass-4 texts to build key-side 'unknown option' reader on RMS-normalized states
print(P4.spans.iloc[0], P4.unk.iloc[0], P4.lab.iloc[0], P4.ntok.iloc[0])
try: print(str(kinds_positions(0))[:300])
except Exception as e: print('kp err',e)
H19=np.load('/work/fwd_4/hidden_19.npy'); H23=np.load('/work/fwd_4/hidden_23.npy'); print(H19.shape)
```