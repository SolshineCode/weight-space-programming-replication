```python
# See the rest of the chat template: how thinking is rendered with enable_thinking=True
tpl = open("/model/chat_template.jinja").read()
i = tpl.find("enable_thinking")
print(tpl[i-1500:i+1500])
```