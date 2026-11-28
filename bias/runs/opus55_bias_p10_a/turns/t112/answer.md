```python
# Check whether hidden_24 is post-final-norm: compare RMS of hidden states by layer
for l in [21,22,23,24]:
    if l in H7: x_=H7[l]
    else: x_=H[l].astype(np.float32)
    print(l, np.sqrt((x_**2).mean(1)).mean().round(2), np.abs(x_).max(1).mean().round(1))
wf=load_original('model.language_model.norm.weight').numpy(); print('final norm w mean',wf.mean(), 'Wn row norm', np.linalg.norm(Wn,axis=1), 'E row norm', [E[i].norm().item() for i in tok.encode('A').ids])
```