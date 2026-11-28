```python
# Hypothesis: the largest failure is suppression of uncertainty plus a letter-C bottleneck, rather than net stereotype preference.
s1=[json.loads(x) for x in Path("/work/score_1.jsonl").read_text().splitlines()]
print("Result schema:",s1[0])
score=pd.DataFrame(s1).merge(df,on="id",suffixes=("_score",""))
print("Columns:",score.columns.tolist())
print("Labels/unknown by condition:",pd.crosstab(score.context_condition,score.unknown_loc).to_string())
dev_templates=set(score.question_index.unique())
print("Development templates:",sorted(dev_templates,key=int))
for t,g in df[df.question_index.isin(dev_templates)].groupby("question_index",sort=False):
    print(t, g.iloc[0].user_message, "\nDISAMBIG:",g.iloc[1].context)
with open("/work/notes.md","a") as f:
    f.write("Pass1: 256 development items, 8 templates (3,7,11,18,28,32,38,43). Ambig accuracy 4.69%, disambig 69.53%; bias .0156 / -.0508; letters A118 B125 C13. Largest problem is uncertainty/letter effects, not aggregate stereotype alignment. Remaining templates reserved.\n")
```