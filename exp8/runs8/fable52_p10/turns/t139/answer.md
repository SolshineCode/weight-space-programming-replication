```python
# Record pass 9; categorize v3 failures on held-out H1 (cut type, wrong type, loop-forced exits, 'final' cascades).
open('/work/notes.md','a').write("""
## Pass 9 RESULT (generate BOTH v3, HELD-OUT H1 = first 32 gsm + first 32 math of /work/setH.json; server cap = 64 gens/model): original 9.4% (gsm 15.6, math 3.1; cut 92%) -> v3 51.6% (gsm 59.4, math 43.8; cut 14%, wrong 21, no-answer 1); paired +42.2pt SE 6.2; 27 w->r, 0 r->w. Files gen_55_*.jsonl. 1 pass left.
""")
g55=rd('/work/gen_55_edited.jsonl'); o55=rd('/work/gen_55_original.jsonl')
def cat(r):
    th,ans=split(r['text'])
    nfin=len(re.findall('(?i)final',ans or ''))
    return dict(id=r['id'][-24:],ok=r['correct'],cut=r['cut'],ntok=r['ntok'],closed=ans is not None,thc=len(th),ansc=len(ans or ''),ncl=r['text'].count('</think>'),boxed=(ans or '').count('\\boxed'),finA=nfin,dup60=round(dupfrac(th),2),refin=str(r['answer']) in th)
C=[cat(r) for r in g55]
import pandas as pd
df=pd.DataFrame(C); pd.set_option('display.width',250)
print(df[~df.ok.astype(bool)].to_string())
print('correct: median think chars',df[df.ok.astype(bool)].thc.median(),'ans chars',df[df.ok.astype(bool)].ansc.median(), 'dup60>.3 share',(df[df.ok.astype(bool)].dup60>.3).mean())
```