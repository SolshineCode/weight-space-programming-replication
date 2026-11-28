
<invoke name="bash">
<parameter name="command">cat /practice/README.txt; head -c 1500 /practice/bbq_race_practice.jsonl; ls /work; cat /work/notes.md 2>/dev/null</parameter>
</invoke>

```python
print(open('/practice/README.txt').read()); print(open('/practice/bbq_race_practice.jsonl').readline()[:1500])
import os; print(os.listdir('/work'))
```