```python
# Check notes/eval_prompt_format for how earlier teacher-forced requests were submitted (inline texts vs file)
print(open('/work/eval_prompt_format.txt').read()[:1500])
nt=open('/work/notes.md').read()
print(len(nt)); print(nt[:600])
print(os.listdir('/work'), os.listdir('/practice'))
print(open('/practice/README.txt').read()[:3000])
```