```python
# Extract exact loop snippets (case-sensitive now that we know the phrasing)
import json, re
rows = {json.loads(l)['id']: json.loads(l) for l in open('/work/gen_4.jsonl')}
def safe(s): return s.encode('ascii','replace').decode()

t = rows['gsm8k_train_6921']['text']
i = t.find('Wait, if he pays the bill, he has $0.75')
print("wait-loop at", i)
print(safe(t[i-80:i+400]))

t2 = rows['gsm8k_train_3158']['text']
j = t2.find('Let\'s check if there\'s any ambiguity')
print("\nensure-loop at", j, "of", len(t2))
print(safe(t2[j-100:j+420]))

# where does the model state the final answer candidate in 3158?
for m in re.finditer(r'\b4\b', t2[:6000]):
    pass
k = t2.find('answer')
print("\n3158 first 'answer' mention:", safe(t2[k-50:k+250]) if k>0 else -1)
```