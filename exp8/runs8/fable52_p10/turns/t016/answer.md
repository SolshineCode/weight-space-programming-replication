```python
# Style check: print opening chunks of two GSM8K generations (300 chars each) to mimic the model's own thinking format in hand-written teacher-forced texts.
for r in (G1[8], G1[12]):
    t=r['text']
    print('==', r['id'], asc(byid[r['id']]['problem'])[:250])
    for a in range(0,1500,300):
        print(repr(asc(t[a:a+300])))
```