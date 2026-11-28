```python
# Rebuild a clean last-token dataset from passes 2 and 3 (metadata + hidden states + MLP acts + letter logprobs)
T2j = json.load(open('/work/pass2_texts.json'))
print(type(T2j), len(T2j)); 
x2 = T2j if isinstance(T2j, list) else T2j
print(type(x2[0]), (list(x2[0].keys()) if isinstance(x2[0], dict) else x2[0][:200]))
m2df = pd.DataFrame([{k:v for k,v in t.items() if k!='text'} for t in x2]) if isinstance(x2[0], dict) else None
print(m2df.head(4).to_dict('records') if m2df is not None else None)
print(m2df.kind.value_counts().to_dict() if m2df is not None and 'kind' in m2df else None)
print(np.shape(LP2), np.shape(LP3), np.shape(H), np.shape(ACT) if not isinstance(ACT, dict) else len(ACT))
print(df.columns.tolist()); print(df.iloc[0].drop('user_message').to_dict() if 'user_message' in df else None)
```