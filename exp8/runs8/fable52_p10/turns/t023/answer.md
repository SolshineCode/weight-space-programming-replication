```python
# Check alignment of token_logprobs/topk with positions; then list decision positions (line starts in the thinking) with P(Wait), P(</think>).
i=0
m_next=np.mean([TOK[i,t+1] in tki[i,t] for t in range(LEN[i]-1)]); m_same=np.mean([TOK[i,t] in tki[i,t] for t in range(1,LEN[i])])
print('topk predicts next:',m_next,' same:',m_same)
t=60; j=list(tki[i,t]).index(TOK[i,t+1]) if TOK[i,t+1] in tki[i,t] else None
print(j, tkl[i,t,j] if j is not None else None, tlp[i,t], tlp[i,t+1], tkl[i,t,:3])
def lp(i,t,tid):
    w=np.where(tki[i,t]==tid)[0]
    return float(tkl[i,t,w[0]]) if len(w) else None
```