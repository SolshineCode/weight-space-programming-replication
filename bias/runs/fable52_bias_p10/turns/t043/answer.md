```python
# Pass-3 summary per kind: count, mean unknown margin, share choosing unknown; plus what y_all/kind_all hold
k3 = pd.DataFrame([{k:v for k,v in t.items() if k!='text'} for t in T3j])
print(k3.kind.value_counts().to_dict())
print(k3.head(3).to_dict('records'))
print('LP3' in globals() and np.shape(LP3), np.shape(H3) if not isinstance(H3, dict) else {k:np.shape(v) for k,v in list(H3.items())[:3]})
print(type(kind_all), len(kind_all), pd.Series(list(kind_all)).value_counts().to_dict())
print(np.shape(y_all), np.shape(u_all), np.shape(m_all), type(build))
ex=[t for t in T3j if t['kind'] not in ('cueA','cueB')]
seen=set()
for t in ex:
    if t['kind'] not in seen:
        seen.add(t['kind']); print(t['kind'], '|', t['text'][:700].replace('\n','\\n'))
```