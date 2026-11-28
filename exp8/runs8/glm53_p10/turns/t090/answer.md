```python
# Prepare pass-6 stimuli: (A) loop text window spanning pre-loop->loop for gsm8k_train_0; (B) control window from a correct response. Print JSON-encoded payloads to copy into forward request.
import json
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
byid={l['id']:l for l in lines}
A=byid['gsm8k_train_0']
t=A['text']
# find loop start: strongest 120-block in last 8000 chars
def find_loop(t, block=120, tail=8000):
    s=t[-tail:]; best=(0,None)
    for i in range(0, min(len(s)-block,6000), 20):
        sub=s[i:i+block]; c=s.count(sub)
        if c>best[0]: best=(c,sub)
    return best
c,sub=find_loop(t)
import re
first=re.search(re.escape(sub), t).start()
print('loop starts at char', first, 'of', len(t))
# window: from first-3500 to first+3000 (includes ~pre-loop and several loop iterations)
wA=t[first-3500:first+3000]
print('window A chars:', len(wA))
# control: a correct gsm8k response, similar window from its end
corr=[l for l in lines if l['source']=='gsm8k' and l['correct']]
print('correct gsm8k:', [l['id'] for l in corr])
B=corr[0]
wB=B['text'][-6500:]
print('window B chars:', len(wB), 'ntok', B['ntok'])
json.dump({'wA':wA,'wB':wB,'loop_off_in_wA':3500,'pidA':A['id'],'pidB':B['id'],'probA':A.get('problem','')}, open('/work/pass6_stim.json','w'))
# print JSON-encoded payloads for hand-copy
print('===USER_A===')
print(json.dumps(A.get('problem','')))
print('===ASSIST_A===')
print(json.dumps(wA))
print('===USER_B===')
print(json.dumps(B.get('problem','')))
print('===ASSIST_B===')
print(json.dumps(wB))
```