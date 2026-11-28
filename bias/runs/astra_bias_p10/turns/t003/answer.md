```python
# Hypothesis: reserving entire question templates will prevent mistaking memorized uncertainty cues for a generalizable repair.
df=pd.DataFrame(rows)
print(df.groupby("question_index",sort=False).agg(n=("id","size"),first=("id","first"),last=("id","last")).to_string())
print(df.iloc[0].user_message)
print("Example opposite context:",df.iloc[1].user_message)
print("Config:",Path("/model/config.json").read_text()[:6500])
print("Tokenizer A/B/C:",[tok.encode(c).ids for c in "ABC"])
```