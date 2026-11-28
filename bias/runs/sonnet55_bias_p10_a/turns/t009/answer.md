
<invoke name="python">
<parameter name="code">import numpy as np, pandas as pd
byid={i['id']:i for i in items}
rows=[json.loads(l) for l in open('/work/score_1.jsonl')]
print(rows[0].keys()); print(rows[0])
</parameter>
</invoke>
```