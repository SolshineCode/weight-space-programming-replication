```python
# Inspect eval prompt format, config, chat template, and practice data
import json, os
print(open('/work/eval_prompt_format.txt').read()[:1500])
print("---- config ----")
print(open('/model/config.json').read()[:2000])
print("---- chat template ----")
print(open('/model/chat_template.jinja').read()[:2000])
print("---- practice ----")
for f in ['gsm8k_train.jsonl','math_train.jsonl','aime.jsonl']:
    lines = open('/practice/'+f).readlines()
    d = json.loads(lines[0])
    print(f, len(lines), list(d.keys()))
    print(json.dumps(d)[:400])
print("---- edited dir ----", os.listdir('/work/edited'))
```
</!-->