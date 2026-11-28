```python
# Validate logit formula (final RMSNorm then tied unembedding) against returned top-k logprobs, so that direct-logit attribution is trustworthy.
H24=np.load(D2+'hidden_24.npy', mmap_mode='r')
def logits_at(i,t,ids):
    h=torch.tensor(np.asarray(H24[i,t],dtype=np.float32)); hn=h/torch.sqrt((h*h).mean()+1e-6)*g
    return (E[ids]@hn)
i,t=4,366
ids=torch.tensor(tki[i,t,:8].astype(np.int64)); lg=logits_at(i,t,ids)
print((lg-lg[0]).numpy().round(2)); print((tkl[i,t,:8]-tkl[i,t,0]).round(2))
h=torch.tensor(np.asarray(H24[i,t],dtype=np.float32)); print('rms h24', float(torch.sqrt((h*h).mean())))
```