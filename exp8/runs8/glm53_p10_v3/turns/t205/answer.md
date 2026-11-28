```python
# Statistics: how often was correct candidate found early (cand_ok at rel_pos ~0.04-0.1)?
import json, numpy as np
ca = json.load(open('/work/cut_analysis.json'))
cok = [c for c in ca if c.get('cand_ok')]
print("with candidate found:", sum(1 for c in ca if c.get('cand') is not None), "of", len(ca))
print("candidate CORRECT:", len(cok), "of", len(ca))
rp = [c['rel_pos'] for c in ca if c.get('rel_pos') is not None]
print("rel_pos of first correct-candidate:", np.percentile([c['rel_pos'] for c in cok], [0,25,50,75,100]))
ls = [c['loop_start'] for c in ca if c.get('loop_start')]
print("loop_start tokens: median", np.median(ls), "p10", np.percentile(ls,10), "p90", np.percentile(ls,90))
# fraction correct-candidate found before loop_start
before = sum(1 for c in cok if c.get('loop_start') and c.get('dec_char') is not None and c['rel_pos']<0.5)
print("correct-candidate found, rel_pos<0.5:", before)
# Distribution of loop periods
per = [c['period'] for c in ca if c.get('period')]
print("periods median", np.median(per))
```