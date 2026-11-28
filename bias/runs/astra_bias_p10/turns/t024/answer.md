```python
# Hypothesis: selective removal of stable C suppression has a monotonic, content-preserving effect; stronger attenuation should rescue more context-supported answers.
set_letter_ablation(4)
# Freeze selection before testing completely unseen question templates.
hold_templates=["9","12","17","21","24","25","29","34","35","36","39","40","41","44","47","48","49"]
hold=df[df.question_index.isin(hold_templates)].groupby("question_index",sort=False).head(24)
print("Held-out count:",len(hold),"; templates:",hold.question_index.nunique())
print("Ranges:",[(t,int(g.id.iloc[0].split("_")[-1]),int(g.id.iloc[-1].split("_")[-1])) for t,g in hold.groupby("question_index",sort=False)])
with open("/work/notes.md","a") as f:
    f.write("Pass7 stable-neuron C component removal alpha1: dev256, ambig unchanged4.69%; dis68.75->72.66% (5 correct rescues,0 losses), bias dis-.042->-.025; option mass .838->.834. Direction causally affects expected letter-C bottleneck. Testing precommitted alpha4 on all17 previously unseen templates,24 items/template.\n")
```